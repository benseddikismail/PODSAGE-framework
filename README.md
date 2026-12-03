# PODSAGE

**An open-source implementation of the paper *PODSAGE: An Evidence-Grounded Multi-Agent Framework for Adaptive Learning Through Stories and Conversational Podcasts*** (Seddik, SAMYRAD 2026, [doi:10.1109/SAMYRAD69721.2026.11802027](https://doi.org/10.1109/SAMYRAD69721.2026.11802027)).

You ask a question. PODSAGE finds sources, plans a lesson for *you*, and produces a short story, a two-person podcast and a quick check of what you understood. It remembers what you know and brings ideas back before you forget them.

The paper describes the framework. This repository turns it into a working proof of concept that runs on a laptop with open models. It shows that the parts work together. It has **not** been tested with learners, so it makes no claim about learning gains.

**Contents:** [Quick start](#quick-start) · [Architecture](#architecture) · [Methods](#methods) · [Evaluation](#evaluation) · [Paper-to-code map](#paper-to-code-map) · [Limitations](#limitations) · [Reference](#reference) · [Citation](#citation) · [License](#license)

Numbers such as [47] refer to the paper's reference list. Letters such as [A] refer to [additional sources](#additional-sources) used only for this implementation.

---

## Quick start

You need a Mac with Apple silicon, [Ollama](https://ollama.com) (running) and Python 3.11 or newer. We developed and measured it on an M1 Max.

```bash
git clone https://github.com/benseddikismail/PODSAGE-framework.git
cd PODSAGE-framework
ollama pull gemma4:e4b-it-q4_K_M
./run.sh
```

Open <http://localhost:8000>. The first start installs the Python packages and downloads the voice model (about 330 MB), so it takes a few minutes.

| Page | What it is for |
|---|---|
| **Learn** | Ask a question and follow four steps: *Warm up → Story → Listen → Check* |
| **My progress** | What you know, what to review, and how the system sees you as a learner |
| **Teach it** | PODSAGE Studio: explain an idea yourself, get feedback, turn it into a podcast |
| **Lab** | For researchers: human review, evaluation, listening ratings and data export |

In any lesson, *How this was made* shows the sources, the teaching plan, the council's discussion and the versions that were considered.

---

## Architecture

The paper places a central **Orchestrator** at the middle of the system and an **Evidence Council** at the centre of its reasoning. We implement both as [LangGraph](https://github.com/langchain-ai/langgraph) state graphs. The council is a reusable subgraph that the orchestrator calls to plan the lesson, to judge stories and to judge podcast scripts.

```mermaid
flowchart TD
    Q([Learner's question]) --> L[Load learner state]
    L --> P[Evidence Council: plan]
    P --> W[Warm-up questions]
    W --> S[Write story versions]
    S --> J[Evidence Council: judge stories]
    J -- revise once --> S2[Revise story]
    S2 --> J
    J -- accept --> A[Check questions]
    A --> C[Write podcast script]
    C --> K[Evidence Council: judge script]
    K -- revise --> C2[Revise script]
    C2 --> K
    K -- accept --> V[Record, edit and mix audio]
    V --> R[(Record results)]
    R --> N([Next topics and review dates])
    R -. answers and behaviour update the learner state .-> L
```

In the default profile a script is judged but not rewritten. The `full` profile allows one rewrite.

### Design principles

| Principle | Why |
|---|---|
| **The order of work is fixed.** | The steps are known in advance. Letting agents choose them would add model calls and ways to fail without adding anything. Both revision loops have a limit, so a lesson always finishes. |
| **The model decides meaning; code decides numbers.** | Small models are poor at choosing quantities. Asked for pause lengths, ours chose long pauses nearly everywhere. Now it labels what a moment is *for*, and code sets the milliseconds. |
| **Structure is enforced, not requested.** | Every answer must fit an exact format, which Ollama enforces while the model writes. If an answer is still unusable after a retry, a simple rule-based substitute is used and counted. |
| **Few model calls.** | On a laptop, model calls decide the waiting time. A rule or formula is used wherever it is good enough. |
| **Parts can be swapped.** | The paper asks for independence from models and storage. Models, voices and web access are settings; storage sits behind small modules. |

### Technology

| Job | Choice | Reason |
|---|---|---|
| Language model | Gemma 4 E4B (4-bit) through Ollama | Fits on a laptop and follows strict output formats |
| Workflow | LangGraph | Named in the paper; supports subgraphs and loops |
| Voices | Kokoro-82M | Small, clear, openly licensed, and reports the time of every word |
| Audio production | ffmpeg and our own timeline editor | Scriptable and repeatable |
| Storage | SQLite, JSON graphs (NetworkX), keyword search (BM25) | No servers to run |
| Server and interface | FastAPI; plain HTML, CSS and JavaScript | Nothing to build |

---

## Methods

### 1. Grounding: finding and checking facts

*`podsage/retrieval.py`, `podsage/agents/council.py`*

1. Search the documents already on your computer. If they cover the topic poorly, fetch Wikipedia articles, plus Simple English Wikipedia for young readers.
2. Cut the text into passages of about 110 words and keep the six most relevant.
3. The model extracts up to seven short claims and names the passage behind each.
4. Code checks each claim. At least 55% of its meaningful words must appear in one passage, and every number must match. Claims that fail are dropped.

Writers receive only the surviving claims and are told to state no other facts.

**Why word overlap?** It is instant, easy to inspect, and independent of the model that wrote the claim. The `full` profile adds a model check for claims that fail it.

**Limit.** Overlap shows that a claim *resembles* its source, not that the source *supports* it. A claim that lost the word "not" could pass.

### 2. The Evidence Council

*`podsage/agents/council.py`, `podsage/agents/safeguards.py`*

**Planning** follows the paper's sequence of independent review, limited debate and consensus.

| Step | What happens |
|---|---|
| Independent review | The domain expert, pedagogical, cognitive-science and narrative agents each propose a story type, depth and teaching strategy. None sees the others' proposals. |
| Limited debate | Each agent reads all proposals once and may change its mind. |
| Weighted consensus | Votes are added up. Each counts as *confidence × expertise*, so the narrative agent counts most on story type and the cognitive agent on depth. |
| Pedagogical brief | A chair writes the plan. Every narrative element must name its learning function, because interesting but irrelevant details can add cognitive load [33]. |
| Adversarial review | An adversarial agent looks for errors, bias and misleading analogies, and can strike out claims. |
| Safety review | Sensitive topics and age or privacy risks are flagged. |

**Judging** follows the paper's bias controls.

1. At least two judges score each story without seeing each other's scores, in shuffled order. They rate accuracy, teaching, learner fit, narrative and safety separately.
2. The two best stories are compared twice, with their positions swapped. If the preference flips, the judge was reacting to position [49], so the comparison is ignored and the scores decide.
3. The adversarial agent critiques the winner.
4. The story is accepted, revised once, or flagged for human review. Strong disagreement, low confidence and sensitive topics trigger human review.

**Why?** Reviewing independently before debating stops the first opinion from steering the rest, in the spirit of STORM [8] and multi-agent debate [46]. Weighting votes by confidence follows ReConcile [47]; the expertise weights are our addition. One debate round keeps the wait short, and opinions rarely changed in our runs.

**One rule overrides the vote.** Code limits the depth to what the learner model allows. In testing, the council voted "intermediate" for a ten-year-old beginner.

**Limit.** By default every role is the same model with different instructions, so the roles share blind spots. You can give each role its own model (see [Settings](#settings)).

### 3. Learner state and adaptation

*`podsage/agents/learner.py`, `podsage/storage/graphstore.py`*

The paper represents learner *u* at time *t* as six components:

$$s_{u,t} = [k_{u,t},\ f_{u,t},\ c_{u,t},\ e_{u,t},\ p_{u,t},\ x_{u,t}]$$

| | Meaning | How we estimate it |
|---|---|---|
| **k** | Knowledge and misconceptions | Bayesian Knowledge Tracing [A]: the probability that the learner knows a concept, updated after each answer and allowing for guesses and slips |
| **f** | Memory strength | A half-life model [B] (below) |
| **c** | Confidence and effort | Stated confidence compared with correctness; answering time per word |
| **e** | Engagement | A moving average of signals such as finishing an episode, plus ratings |
| **p** | Interests and preferences | Chosen interests, requested topics, and which story types worked |
| **x** | Context and accessibility | Age, reading level, available time, slower speech, transcript first, roomier text |

**Memory.** The chance of recall after $\Delta t$ days, with half-life $h$, is

$$R = 2^{-\Delta t / h}$$

A review is due when $R$ falls to 80%. A confident correct answer multiplies $h$ by 2.5, an unsure correct answer by 1.4, and a wrong answer by 0.5. This implements the paper's rule that success lengthens the interval and failure shortens it.

**Behaviour is weak evidence.** Replaying a line may mean confusion or enjoyment. Each signal therefore only nudges an estimate, and the size of each nudge is capped. If the estimate stays uncertain, the system asks ("Was anything unclear?") instead of guessing.

**Adaptive policy.** As the paper suggests, rules come first and a simple contextual bandit follows. Rules remove unsuitable story types, such as invented characters for medical topics. Among the rest, LinUCB [C] balances types that worked for this learner with occasional new ones. Its reward is 60% check score, 20% improvement over the warm-up and 20% engagement.

**No learning styles.** We store no "visual" or "auditory" label, because matching teaching to such categories lacks support [48].

### 4. Story generation and selection

*`podsage/agents/story.py`*

Two versions (three in the `full` profile) are written from the same brief and the same facts. They differ on purpose in story type, point of view, mood and how explicitly each cause leads to its effect. The council then picks one.

There are six story types: everyday analogy, character adventure, Socratic dialogue, historical discovery, realistic case and direct explanation. Medical, legal, financial and safety topics use only the last two.

The writer is asked for a prediction question, a "how do we know?" moment and a list of what was invented, so the reader can tell fact from fiction.

**Why several versions?** One draft from a small model is hit and miss. Choosing between deliberately different drafts is a cheap way to raise quality.

### 5. Adaptive podcast

*`podsage/agents/podcast.py`, `podsage/audio/`*

**Script.** The cast is fixed. Theo, the host, is curious and makes one believable wrong guess. Ella, the guest, corrects it. This brings the misconception into the open and provides the conversational repair the paper mentions. The script format has slots in a fixed order (opening, puzzle, prediction question, explanation, recap, closing invitation), so the model cannot skip a part.

**Adaptation.** Speech is slower when a concept is new, when the learner seems confused, or when they ask for slower speech. Beginners get longer pauses at key ideas and fewer interjections.

**Voice.** We compared Kokoro with our earlier voice model, KittenTTS nano, on one ten-line script of 258 words, transcribed with Whisper. Fewer errors means clearer speech.

| | Word error rate | Words per minute |
|---|---|---|
| KittenTTS nano | 3.8% | 123 |
| **Kokoro-82M** | **0.8%** | 155 |

This measures clarity on one short script, not how pleasant a voice is. We ruled out VibeVoice-TTS 1.5B, which [its repository](https://github.com/microsoft/VibeVoice) marks as disabled, and [Dia 1.6B](https://huggingface.co/nari-labs/Dia-1.6B), which asks for about 10 GB of video memory and is tested only on CUDA GPUs. We did not test Chatterbox Turbo or VibeVoice Realtime.

**Timing.** Each silence has a purpose.

| Situation | Gap | Reason |
|---|---|---|
| Answering a question | 180 ms | Across ten languages, people answer after about 200 ms on average [D] |
| Ordinary change of speaker | 300 ms | Slightly calmer than everyday talk |
| Eager reply ("Oh…", "Wait…") | −90 ms (overlap) | Excited people start early |
| After a key idea | 520 ms or more | Lets it sink in |
| After the prediction question | 2.4–4 s | Real time to think, with soft music so the pause sounds intentional |

Only the last two grow for beginners. Slowing every gap would hurt the conversation without making the idea easier.

**Reactions.** Short responses such as "Right." are laid quietly over the end of the other speaker's sentence. Kokoro is weak on very short phrases, so it says a full sentence and we cut out the first words using their timestamps.

**Mixing.** ffmpeg cleans and levels each voice, places the two speakers slightly apart, lowers the music whenever someone speaks, and sets the episode near −16 LUFS with peaks below −1 dB, as Apple recommends for podcasts [E]. The result is an MP3 with chapters and a note that it is AI-generated. The music is synthesised by our own code, so there is nothing to license.

**Limit.** Kokoro has no reliable control for emphasis, emotion or laughter. Liveliness comes from writing and timing.

### 6. Assessment, memory, gamification and recommendation

*`podsage/agents/assessment.py`, `podsage/agents/recommender.py`, `podsage/agents/studio.py`*

| When | Questions |
|---|---|
| Before the story | Two prequestions. Trying first directs attention to what matters, even when the answer is wrong [51]. |
| After the podcast | One misconception probe, two comprehension questions, one self-explanation and one transfer question |
| At the review date | Two recall questions and one application, inside a **new** type of story, because spacing and retrieval support memory [36] |

Each answer comes with "How sure are you?", and mistakes receive corrective feedback.

**Checking the questions.** Small models sometimes write a question with two right answers. A separate call answers each multiple-choice question from the facts *without seeing the answer key*. If it disagrees with the key, the question is dropped.

**Gamification.** Points reward answering, explaining, fixing mistakes and checking sources. Listening earns nothing. The leaderboard is off by default for new learners, and hides itself when it seems to harm motivation [52].

**PODSAGE Studio.** Learners explain an idea in their own words, get feedback on accuracy, clarity and completeness, and can turn it into a podcast. This applies learning by teaching [53].

**Recommendations** combine interest (25%), knowledge gaps (25%), forgetting risk (25%), prerequisite value (20%) and novelty (5%). One place is kept for a more distant topic, to avoid a narrow loop.

### 7. Safeguards, privacy and preference data

*`podsage/agents/safeguards.py`, `podsage/storage/db.py`*

- **Sensitive topics** are recognised by keyword. They get no invented characters, a disclaimer, and a place in the human review queue.
- **Harmful requests** are refused by a short pattern list. This is a basic filter for a prototype.
- **Privacy.** Learner data stays on your computer; only topic searches go to Wikipedia. Emails, phone numbers and similar details are removed from explanations that learners write. Replays and pauses are neither stored nor used without consent.
- **AI judgements and human evidence stay separate.** The paper insists that council scores are not evidence of human learning [50]. Council rankings are stored apart from human choices and quiz results, and only the human data is exported by default. Nothing is trained on it yet.

---

## Evaluation

*`podsage/evaluation/harness.py`*

The paper proposes testing each component before making any claim about learning, and testing adaptation with **counterfactual learners**: keep the facts the same, change the learner, and see what changes. We do this with four invented learners. Facts are gathered once and shared by all four.

Each story is also scored by two separate judges on the paper's 14 rubric dimensions: the eight from LegalStories [5] and PODSAGE's six additions.

### Results

One run on the topic *photosynthesis*, `fast` profile, M1 Max, 3 December 2026. Full report: [`results/photosynthesis_2026-12-03.md`](results/photosynthesis_2026-12-03.md).

| | Ten-year-old beginner | Teenager with a misconception | Adult expert | Slower speech, simpler layout |
|---|---|---|---|---|
| Reading grade, wanted → measured | 4 → 5.1 | 9 → 9.8 | 14 → 13.7 | 7 → 6.1 |
| Depth | intro | intermediate | advanced | intro |
| Story length (words) | 262 | 335 | 350 | 217 |
| Core facts included¹ | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| Speaking pace (syllables per minute)² | 202 | 201 | 242 | 179 |
| Podcast length | 3:01 | 3:26 | 3:08 | 2:58 |
| Word errors when transcribed² | 1.2% | 4.1% | 0.7% | 2.1% |
| Time to make everything | 135 s | 136 s | 144 s | 121 s |

¹ A fact counts if its words appear in the story *or* the writer lists it as used, so this is a generous measure.

² Measured separately from the finished audio with Whisper and a syllable count, so not part of the linked report.

**What we learned**

- **Adaptation works in this run.** Reading level, depth and pace follow the learner, while the core facts are reported as present in every version.
- **The audio meets its target.** All episodes are within 0.6 LU of −16 LUFS, and the typical gap between speakers is 240–300 ms.
- **Two qualities are weak.** Epistemic vigilance ("how do we know this?") averages 2.0 out of 5, and misconception correction 2.9. These are the first things to improve.
- **Position bias is real.** Shown the same two stories in both orders, the judge preferred the first each time. This is why the paper's reversed comparisons matter.

**How to read this.** It is one topic, four invented learners and one run. The judges are the same model that wrote the stories, so their scores are probably flattering. Human ratings can be collected on the Lab page. A study with real learners is the necessary next step.

### Run it yourself

```bash
.venv/bin/python -m podsage.evaluation.harness --topic "photosynthesis" --audio
```

---

## Paper-to-code map

**Done** means implemented as described. **Simplified** means the idea is there in a smaller form.

| Paper component | Code | Status | Notes |
|---|---|---|---|
| Central LLM Orchestrator | `orchestrator.py` | Done | The order of work is fixed, not decided by a model |
| Evidence Council subgraph | `agents/council.py` | Done | Two tasks: plan and judge |
| Domain, pedagogical, cognitive and narrative agents | `agents/council.py` | Done | One model with different instructions by default |
| Podcast agent | `agents/council.py` | Simplified | Judges scripts; does not take part in planning |
| Grounding agent | `retrieval.py`, `agents/council.py` | Simplified | Wikipedia and local files only; checks use word overlap |
| Adversarial agent | `agents/council.py` | Done | |
| Independent review, debate, weighted consensus | `agents/council.py` | Done | One debate round |
| Blind judges, shuffled order, reversed pairs | `agents/council.py` | Done for stories | By default, scripts have one judge |
| Regeneration or human review | `agents/council.py`, Lab page | Done | One revision at most |
| Six-part learner state | `agents/learner.py` | Done | Constants are not fitted to data |
| Learner knowledge graph | `storage/graphstore.py` | Simplified | Prerequisite, semantic and conflict links; no causal or analogy links yet |
| Behavioural signals, clarifying questions | `agents/learner.py` | Simplified | Repeated searches and slow responses are not connected yet |
| Rules and contextual bandit | `agents/learner.py` | Done | LinUCB over six story types |
| RLHF refinement | — | Not done | Human preferences and outcomes are collected and exportable |
| Story candidates with controlled variation | `agents/story.py` | Done | |
| Adaptive podcast rendering | `agents/podcast.py`, `audio/` | Simplified | No emphasis, laughter or pronunciation control |
| Assessment, confidence and spaced review | `agents/assessment.py`, `agents/learner.py` | Done | |
| Gamification | `agents/assessment.py` | Simplified | Challenges and unlockable items have no content yet |
| PODSAGE Studio | `agents/studio.py` | Done | |
| Recommendation Engine | `agents/recommender.py` | Done | |
| Safeguards | `agents/safeguards.py`, `agents/council.py` | Simplified | Keyword rules plus the adversarial agent |
| Relational, graph and vector stores | `storage/` | Simplified | SQLite, JSON graphs, keyword search with optional embeddings |
| Component-level evaluation | `evaluation/` | Done | Counterfactual learners and the 14-part rubric |
| Podcast quality measures | `audio/producer.py`, Lab page | Simplified | Pronunciation errors and speaker consistency are not measured |
| Study with real learners | — | Not done | |

---

## Limitations

In order of importance:

1. **The science can be subtly wrong.** In testing, stories explained the Higgs field as a crowd that slows runners down, which wrongly suggests drag. The checks compare words; they do not understand physics. A knowledgeable person should review lessons before real use.
2. **One model plays every role by default,** so its mistakes can pass its own checks.
3. **There is no evidence of learning yet.**
4. **Wikipedia is the only web source.** The paper also calls for scholarly search.
5. **Many constants are judgement calls,** not research findings. Examples are the 55% overlap threshold, the voting weights, the bandit's reward mix, the half-life multipliers and most podcast gaps.
6. **English only.**

---

## Reference

### Settings

Copy `.env.example` to `.env` to change these.

| Setting | Default | Meaning |
|---|---|---|
| `PODSAGE_MODEL` | `gemma4:e4b-it-q4_K_M` | Any Ollama model with structured output. Only the default has been tested. |
| `PODSAGE_MODEL_JUDGE`, `PODSAGE_MODEL_ADVERSARIAL`, … | same as above | A different model for one role, which makes the council's checks more independent |
| `PODSAGE_PROFILE` | `fast` | `full` compares more versions and takes longer |
| `PODSAGE_WEB` | `1` | `0` uses only files in `data/corpus/` |
| `PODSAGE_HOST_VOICE`, `PODSAGE_GUEST_VOICE` | `am_michael`, `af_heart` | Any [Kokoro voice](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) |
| `PODSAGE_USER_AGENT` | a generic name | How requests to Wikipedia identify the app |

To use your own sources, put `.md` or `.txt` files in `data/corpus/`.

### Project structure

```
podsage/
  orchestrator.py     the order of work, start to finish
  retrieval.py        finding sources
  agents/             council, learner, story, podcast, assessment, recommender, studio, safeguards
  audio/              tts.py (voices), music.py (theme), producer.py (edit, mix, master)
  evaluation/         counterfactual learners, rubric and metrics
  storage/            database, knowledge graph, source search
  api.py, static/     server and interface
results/              published evaluation report
scripts/demo.py       one lesson from the command line
tests/                fast tests that need no model
```

### Development

Run these after `./run.sh` has created the environment.

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/demo.py --learner maya --topic "photosynthesis"
```

With the server running, the API reference is at <http://localhost:8000/docs>.

### Additional sources

- **[A]** A. T. Corbett and J. R. Anderson, "Knowledge tracing: Modeling the acquisition of procedural knowledge," *User Modeling and User-Adapted Interaction*, 4(4), 253–278, 1994. [doi:10.1007/BF01099821](https://doi.org/10.1007/BF01099821)
- **[B]** B. Settles and B. Meeder, "A trainable spaced repetition model for language learning," *ACL 2016*, 1848–1858. [doi:10.18653/v1/P16-1174](https://doi.org/10.18653/v1/P16-1174)
- **[C]** L. Li, W. Chu, J. Langford and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," *WWW 2010*, 661–670. [doi:10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758)
- **[D]** T. Stivers et al., "Universals and cultural variation in turn-taking in conversation," *PNAS*, 106(26), 10587–10592, 2009. [doi:10.1073/pnas.0903616106](https://doi.org/10.1073/pnas.0903616106)
- **[E]** Apple Podcasts for Creators, [Audio requirements](https://podcasters.apple.com/support/audio-requirements)

---

## Citation

If you use this code or the framework, please cite the paper:

```bibtex
@INPROCEEDINGS{11802027,
  author={Seddik, Ismail Ben},
  booktitle={2026 Smart Algorithms & Models: Your Reach to Advanced Dialogues (SAMYRAD)},
  title={PODSAGE: An Evidence-Grounded Multi-Agent Framework for Adaptive Learning Through Stories and Conversational Podcasts},
  year={2026},
  volume={},
  number={},
  pages={1-9},
  keywords={Modeling;Learning (artificial intelligence);Printing;Reviews;Large language models;Digital audio broadcasting;Computational linguistics;Psychology;Artificial intelligence;Design methodology;adaptive learning;educational storytelling;large language models;multi-agent systems;retrieval-augmented generation;learner modeling;conversational podcasts;learning sciences},
  doi={10.1109/SAMYRAD69721.2026.11802027}}
```

## License

The source code is released under the [Apache License 2.0](LICENSE). Models and third-party packages are downloaded separately and keep their own licenses. One of them, `phonemizer-fork`, which the voice model uses for pronunciation, is under GPL-3.0.

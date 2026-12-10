# Datasets

Issue #1 (Research: datasets). This note lists candidate datasets and their
facts. Each dataset type below is one option, with its trade-off first. The
dataset is chosen in #5 (Define the MVP), based on this note.

Status: reviewed.

All candidates are in English.

## Criteria

A dataset fits when:

1. The queries are text, and every document has text that BM25 can index.
2. Each query has known relevant documents. The labels come from people, or
   follow directly from how the data was built (a caption belongs to its
   clip).
3. It has enough test queries for a stable comparison. A larger set can be
   sampled.

Cost note: one run scores about (test queries × 100) query–document pairs per
reranker. How that maps to API calls and price depends on the API: see
#3 (Research: stack).

## Terms

- **Relevant per query**: how many documents have a positive grade for one
  query, on average.
- **Graded**: a **Grade** with levels, for example 0 = not relevant,
  1 = partly relevant, 2 = fully relevant. A binary grade has only yes or no.

## All candidates

| Dataset | Type | Domain | Document text | Docs | Test queries | Relevant per query | Graded |
|---|---|---|---|---|---|---|---|
| TREC DL 2019 | text | web passages | passage | 8,841,823 | 43 | ~95 (~58 at grade 2+) | yes, 0–3 |
| TREC DL 2020 | text | web passages | passage | 8,841,823 | 54 | ~67 (~31 at grade 2+) | yes, 0–3 |
| SciFact | text | science claims | paper abstract | 5,183 | 300 | 1.1 | no |
| NFCorpus | text | nutrition, medicine | article | 3,633 | 323 | 38.2 | yes, 2 levels |
| FiQA-2018 | text | finance questions | forum answer | 57,638 | 648 | 2.6 | no |
| TREC-COVID | text | COVID questions | paper abstract | 171,332 | 50 | 493.5 | yes, 0–2 |
| ArguAna | text | debate | counterargument | 8,674 | 1,406 | 1.0 | no |
| Touché-2020 v2 | text | debate | argument | 382,545 | 49 | 19.0 | yes, 0–2 |
| VATEX | video captions | 10-s YouTube clips | the clip's other 9 captions | 6,000 clips | 6,000 | 1 | no |
| MSR-VTT | video captions | web video clips | the clip's other 19 captions | 2,990 clips | 2,990 | 1 | no |
| MSVD | video captions | short clips | the clip's other ~39 captions | 670 clips | 670 | 1 | no |
| TVC | video captions | TV show moments | the moment's other 3 captions | 10,841 moments | 10,841 | 1 | no |
| COCO Captions | image captions | everyday photos | the image's other 4 captions | 5,000 images | 5,000 | 1 | no |
| Flickr30k | image captions | everyday photos | the image's other 4 captions | 1,000 images | 1,000 | 1 | no |
| ECCV Caption | image captions | COCO images | the image's other captions | 5,000 images | 1,332 | ~8.5 | no |
| ActivityNet Captions | video moments | YouTube activity videos | none | 4,917 videos | 17,505 | 1 moment | no |
| TVR | video moments | TV shows | subtitles | 2,179 videos | 10,895 (~2,800 about dialogue) | 1 moment | no |
| DiDeMo | video moments | personal videos | none | 1,037 videos | 4,021 | 1 moment | no |
| QVHighlights | video moments | vlogs and news | none | 1,529 videos | 1,542 | ~1.8 windows | yes, 0–4 per 2-s clip |

How to read the table:

- Docs counts the documents a query is searched against, in the test split.
  For moment datasets it counts videos; the number of segments depends on
  the segment length.
- Relevant per query counts every document with a label of 1 or higher.
- TREC DL counts only grades 2 and 3 as relevant in its binary metrics. The
  table gives that count in brackets. See `measuring-rerankers.md`.
- For caption datasets, "test queries" is the number of clips. Each clip
  gives one query; any of its captions can play that role.
- DiDeMo, QVHighlights and ActivityNet Captions fail criterion 1: their
  video segments have no text. They are listed because text could be
  generated for them.

## Text retrieval datasets

**Trade-off.** Labels from people, often several relevant documents per
query, often graded. Not video.

**How a test works.** Each dataset comes with queries, documents and labels.
Nothing needs to be built.

**Notes.**

- TREC DL 2019 and 2020 use the MS MARCO passages (8.8M). They have few test
  queries (43 and 54), but each query has many labelled passages.
- TREC DL grades: 0 = irrelevant, 1 = related, 2 = highly relevant,
  3 = perfectly relevant.
- The MS MARCO dev set, by contrast, has 6,980 queries with 7,437 labels:
  about one relevant passage per query.
- NFCorpus labels were derived automatically from links on the
  NutritionFacts.org website. People did not judge each pair.
- ArguAna queries are full arguments, about 193 words on average. The
  relevant document is the argument's counterargument.
- FiQA questions and answers come from StackExchange and Reddit.
- All can be downloaded as text through `ir_datasets` or Hugging Face
  (`BeIR/<name>`).

**Examples.** The first test query with a relevant document, and its
highest-graded document. Documents are cut.

- TREC DL 2019, query 156493, passage 6139386.
  - Query: "do goldfish grow"
  - Document: "A: The conditions goldfish are kept in plus their diet
    determine how large they will grow. I have seen goldfish grow
    ridiculously large in very small containers …"
  - Label: 3, perfectly relevant.
- TREC DL 2020, query 1030303, passage 7156982.
  - Query: "who is aziz hashim"
  - Document: "Rounding out the IFA leadership team is Aziz Hashim, a
    multi-unit, multi-brand franchisee and president & CEO of NRD Holdings,
    LLC, as vice chair; …"
  - Label: 3, perfectly relevant. The query has four passages with grade 3.
- SciFact, query 1, document 31715818.
  - Query: "0-dimensional biomaterials show inductive properties."
  - Document: "New opportunities: the use of nanotechnologies to manipulate
    and track stem cells. Nanotechnologies are emerging platforms that could
    be useful in measuring, understanding, and manipulating stem cells. …"
  - Label: 1, relevant.
- NFCorpus, query PLAIN-2, document MED-2427.
  - Query: "Do Cholesterol Statin Drugs Cause Breast Cancer?"
  - Document: "Elevated Levels of Cholesterol-Rich Lipid Rafts in Cancer
    Cells Are Correlated with Apoptosis Sensitivity Induced by
    Cholesterol-Depleting Agents. Lipid rafts/caveolae are membrane platforms
    …"
  - Label: 2, direct link (the query page cites the document directly).
- FiQA-2018, query 8, document 566392.
  - Query: "How to deposit a cheque issued to an associate in my business into
    my business account?"
  - Document: "Have the check reissued to the proper payee." (the whole
    document)
  - Label: 1, relevant.
- TREC-COVID, query 1, document 005b2j4b.
  - Query: "what is the origin of COVID-19"
  - Document: "Monophyletic Relationship between Severe Acute Respiratory
    Syndrome Coronavirus and Group 2 Coronaviruses. Although primary genomic
    analysis has revealed that … SARS CoV is a new type of coronavirus …"
  - Label: 2, fully relevant.
- ArguAna, query test-environment-aeghhgwpe-pro02a.
  - Query (645 words): "Being vegetarian helps the environment Becoming a
    vegetarian is an environmentally friendly thing to do. Modern farming is
    one of the main sources of pollution in our rivers. …"
  - Document: "You don't have to be vegetarian to be green. Many special
    environments have been created by livestock farming …"
  - Label: 1, relevant (the document is the query's counterargument).
- Touché-2020, query 1, document ff0947ec-2019-04-18T12:23:12Z-00000-000.
  - Query: "Should teachers get tenure?"
  - Document: "Colleges should abolish the ability for teachers to be
    tenured. Since I assume their opening statement was made in their R1
    post, I will begin mine as well. …"
  - Label: 2, highly relevant.

Label meanings for TREC DL, NFCorpus and TREC-COVID come from ir-datasets.
For SciFact, FiQA, ArguAna and Touché they were not checked in documentation.
The Touché example comes from Hugging Face `mteb/touche2020` (49 queries,
grades 0–2); its card does not say whether it is v2.

**Sources.** https://arxiv.org/abs/2104.08663 (BEIR paper),
https://ir-datasets.com/beir.html, https://ir-datasets.com/msmarco-passage.html.

## Video caption datasets

**Trade-off.** Video text written by people. One relevant document per
query, and it describes the same clip as the query.

**How a test works.** Each clip has several human captions. Take one caption
as the query. Join the clip's other captions into its document. The query's
only relevant document is its own clip.

**Notes.**

- The query and its document describe the same clip, often in similar words.
- A similar clip (for example another clip of a man playing guitar) counts as
  a wrong answer.
- ECCV Caption is the exception: it relabels part of the COCO test set with
  several relevant images per query.
- Five of VATEX's ten captions are "parallel" captions, written to pair with
  its Chinese captions.
- A VATEX clip is a YouTube id plus a time range, for example
  `Ptf_2VRj-V0_000122_000132`. VATEX does not share the videos.
- MSR-VTT: 324 of its 2,990 test clips are in the category "sports/actions"
  (computed). Its official download page is gone; a Hugging Face mirror has
  the annotations. The test split is the id range 7010–9999 by convention.
- MSR-VTT also has a common smaller test set, "1k-A": 1,000 of the test
  clips.
- TVC captions are often about dialogue. Only train and val captions are
  released.

- The captions are noisy. In the first MSR-VTT test clip, two of the 20
  captions repeat two others. In the first MSVD clip (a squirrel eating),
  one caption says "a man is playing guitar".
- COCO Captions and Flickr30k use the common "Karpathy" test splits: 5,000
  and 1,000 images, 5 captions each (computed).
- ECCV Caption lists only relevant images, with no grades. The caption's own
  image is always in its list (computed: 1–19 relevant images per query,
  8.5 on average).

**Examples.** The first item in each test file. The label in every caption
example is "relevant": the query and the document belong to the same item.

- VATEX, clip `5-xGskbsBgI_000055_000065`.
  - Query: "A young man is showing the polish, water. old soft cloth and brush
    needed to polish shoes with."
  - Document (9 captions), starts: "A person is setting up a table to get get
    ready to shine boots / A man is giving instructions on how to polish with a
    brush and polisher. / …"
- MSR-VTT, clip `video7010`.
  - Query: "a clip showing a computer screen which contains instructions"
  - Document (19 captions), starts: "a person explaining how to download song /
    a person is showing what to do on their computer / …"
- MSVD, clip `-4wsuPCjDBc_5_15` (29 captions).
  - Query: "a squirrel is eating a peanut in it s shell"
  - Document, starts: "a chipmunk is eating / a chipmunk is eating a peanut
    / …"
- TVC, moment in `friends_s01e03_seg02_clip_19`, 16.5–33.9 s.
  - Query: "Monica is talking to the others about breaking up with her boyfriend
    and they're all upset about it."
  - Document (3 descriptions), starts: "Monica is in the center of the living
    room talking to others who are seated. / …"
- COCO Captions, image 391895.
  - Query: "A man with a red helmet on a small moped on a dirt road."
  - Document (4 captions), starts: "Man riding a motor bike on a dirt road on
    the countryside. / …"
- Flickr30k, image `1007129816.jpg`.
  - Query: "The man with pierced ears is wearing glasses and an orange hat."
  - Document (4 captions), starts: "A man with glasses is wearing a beer can
    crocheted hat. / …"
- ECCV Caption, caption 552666.
  - Query: "A group of people riding horse back through a field."
  - Relevant: 13 images, including its own image 373119. Every other image of
    the 5,000 counts as not relevant.

**Sources.** https://eric-xw.github.io/vatex-website/download.html,
https://huggingface.co/datasets/friedrichor/MSR-VTT,
https://www.cs.utexas.edu/~ml/clamp/videoDescription/,
https://github.com/jayleicn/TVCaption, https://arxiv.org/abs/2204.03359
(ECCV Caption paper), https://github.com/naver-ai/eccv-caption,
https://huggingface.co/datasets/yerevann/coco-karpathy,
https://huggingface.co/datasets/nlphuji/flickr30k.

## Video moment datasets

**Trade-off.** QVHighlights has graded labels inside the relevant windows.
Except for TVR's subtitles, the segment text must be generated first.

**How a test works.** A query points to a time window inside a video. Each
video is cut into segments, and each segment is a document. A segment is
relevant when it overlaps the labelled window. The segment needs text: only
TVR has it (subtitles).

**Notes.**

- TVR labels each query by what it describes. In val (computed): 74.3% only
  what is visible, 8.8% only the dialogue, 16.8% both. Subtitles can match
  only the last two groups, about 2,800 queries.
- DiDeMo has one labelled moment per query. Four annotators marked its window,
  so the window has several versions.
- QVHighlights labels each 2-second clip inside the relevant windows with a
  score from 0 to 4, from three annotators. Its test labels are public
  (computed: 1,542 queries).
- Video lengths: TVR ~76 s, DiDeMo 25–30 s, QVHighlights ~150 s.

- ActivityNet Captions has several timed sentences per video, but each
  sentence describes a different moment. So the other sentences cannot serve
  as the document text. Its test labels are withheld; val_1 is usable
  (computed: 4,917 videos, 17,505 sentences).

**Generated segment text.** Observations from discussion on 2026-11-30, not
from a source.

- Every dataset in this group except TVR needs generated text for each
  segment. The generation step adds variables that are not the reranker:
  - the caption method: the model and the prompt;
  - the number of frames per segment;
  - the segment length, which the retrieval framing sets (see
    measuring-rerankers.md, QVHighlights).
- Each variable changes the text that BM25 and the rerankers read. A reranker
  comparison then holds only for the one generation setting used.
  measuring-rerankers.md lists this as a pitfall.
- Each variable is a research question of its own.
- The API cost of generation is small: see #3 (Research: stack). The larger
  costs are getting the videos, extracting frames, and building and checking
  the generation step.

**Examples.** The first usable record in each file.

- TVR, query 90200, type "v" (describes only what is visible).
  - Query: "Phoebe puts one of her ponytails in her mouth."
  - Label: the window 16.5–33.9 s of `friends_s01e03_seg02_clip_19`.
  - Subtitles in that window, starts: "Phoebe : You let your guard down. You
    start to care about someone, and.. / - I can go on pretending - Okay! /
    No. / …" The subtitles never mention the ponytail.
- DiDeMo, annotation 31171, a 30-s video in six 5-s chunks (0–5).
  - Query: "person in white is backing up."
  - Label: four annotators' windows, in chunk numbers: [2, 2], [1, 2],
    [1, 1], [2, 2].
- QVHighlights, query 3158, a 150-s video.
  - Query: "A video covering hill and water from a boat"
  - Label: the window 70–110 s, which is twenty 2-s clips. Each clip has
    three annotator scores from 0 to 4; the first clip has [0, 3, 2], the
    second [3, 4, 3].
- ActivityNet Captions, video `v_uqiMw7tQ1Cc`, 55 s.
  - Query: "A weight lifting tutorial is given."
  - Label: the window 0.3–55.2 s.

**Sources.** https://github.com/jayleicn/TVRetrieval,
https://github.com/LisaAnne/LocalizingMoments,
https://github.com/jayleicn/moment_detr,
https://cs.stanford.edu/people/ranjaykrishna/densevid/.

## Sport and outdoor datasets

**Trade-off.** In the sport domain. The queries and labels would have to be
generated, not written by people.

None of these has a second text per item to serve as the document, or
queries with labels. So none is in the table above.

| Dataset | Sport | Text | Labels |
|---|---|---|---|
| SoccerNet-Echoes | football | commentary transcripts of 550 games | none |
| SoccerNet-Caption / MatchTime | football | ~37K commentary lines, one per event | line ↔ moment |
| FineGym | gymnastics | class names, not prose | class labels |
| SportQA | many | 70K+ multiple-choice questions | answer key |
| Text+Berg | mountaineering | ~21K yearbook articles (German, French, English) | none |

No dataset was found for skiing or climbing. A football test would need
generated queries, and its results would depend on how they were generated.

## Open questions

### Questions for other issues

Questions this note raised that it cannot answer.

- When a query has only one known relevant document, how much does that
  distort a comparison of rerankers? This decides whether the video caption
  datasets can test a reranker. See #2 (Research: evaluation).
- Can BM25 index the 8.8M MS MARCO passages of TREC DL on a laptop, and how
  long does it take? See #3 (Research: stack).

### Not checked

- YouCook2, Charades-STA and Ego4D NLQ (video datasets), sport forums, and
  sport subsets of Wikipedia.

## Licenses

"Checked" means the license was read again at the source.

| Dataset | License | Source |
|---|---|---|
| TREC DL (MS MARCO) | non-commercial research only (checked) | https://microsoft.github.io/msmarco/ |
| SciFact | claims CC BY 4.0, abstracts ODC-By 1.0 (checked) | https://github.com/allenai/scifact |
| NFCorpus | free for academic use | https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/ |
| FiQA-2018 | non-commercial use | https://sites.google.com/view/fiqa/ |
| TREC-COVID | per-paper licenses (CORD-19) | https://github.com/allenai/cord19 |
| ArguAna | CC BY 4.0, stated only by the BEIR paper | https://arxiv.org/abs/2104.08663 |
| Touché-2020 v2 | corpus CC BY 4.0 (checked); labels not stated | https://zenodo.org/records/3734893 |
| castorini BM25 runs for TREC DL (`rank_llm_data`) | none stated (checked: no card, no license tag, no license file); the passages are MS MARCO | https://huggingface.co/datasets/castorini/rank_llm_data |
| VATEX | CC BY 4.0 (checked) | https://eric-xw.github.io/vatex-website/download.html |
| MSR-VTT | none found | — |
| MSVD | none stated | https://www.cs.utexas.edu/~ml/clamp/videoDescription/ |
| TVC | none found (code MIT) | https://github.com/jayleicn/TVCaption |
| ECCV Caption | not checked | https://github.com/naver-ai/eccv-caption |
| COCO Captions | CC BY 4.0 for annotations (secondary source) | https://cocodataset.org/#termsofuse |
| Flickr30k | non-commercial research and education | https://shannon.cs.illinois.edu/DenotationGraph/ |
| TVR | none found (code MIT) | https://github.com/jayleicn/TVRetrieval |
| DiDeMo | annotations not stated; videos CC per video | https://github.com/LisaAnne/LocalizingMoments |
| QVHighlights | CC BY-NC-SA 4.0 (checked) | https://github.com/jayleicn/moment_detr |
| ActivityNet Captions | none stated | https://cs.stanford.edu/people/ranjaykrishna/densevid/ |

The Hugging Face copies `BeIR/<name>` all carry the tag `cc-by-sa-4.0`
(checked). That tag is set on the copies and conflicts with several original
licenses.

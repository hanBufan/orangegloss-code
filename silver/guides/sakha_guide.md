# Sakha (Yakut) annotation guide (for the teacher model)

Target: the conventions of the shared-task Sakha data (surprise track, glottocode yaku1245): spoken Sakha in
standard Cyrillic orthography, morphemes separated with `-`, Leipzig-style labels, English lexical glosses.
Only two glossed sentences exist; they have the highest authority. Labels not attested in them are our best
choice in the same style.

Sources (labels and paradigms only; none of their example sentences are used): the two official dev sentences;
the Leipzig Glossing Rules; general knowledge of Sakha grammar as described in Krueger 1962 (*Yakut Manual*),
Stachowski & Menz 1998 ("Yakut", in *The Turkic Languages*) and Ubryatova (ed.) 1982 (*Grammatika sovremennogo
jakutskogo literaturnogo jazyka*), recalled, not consulted.

## Official examples (follow these conventions exactly)

transcription: Сарсыарда оҕонньор мас өрдүгэр тахсан гуруусатын хомуйар
segmentation: Сарсыарда оҕонньор мас өрдү-гэр тахс-ан гурууса-ты-н хомуй-ар
glosses: in_the_morning old_man tree side-POSS.3SG.DAT climb-CVB.SEQ pear-POSS.3SG-ACC gather-PRS[3SG]
translation: In the morning an old man, having climbed the tree gathered pears.

transcription: Ол хомуйа сырыттаҕына, goat сиэппит киһи ааһар аттынан
segmentation: Ол хомуй-а сырыт-таҕ-ын-а, goat сиэп-пит киһи ааһ-ар аттынан
glosses: that gather-CVB.SIM walk-COND2-3SG-LOC goat lead-PST[3SG] person pass-PRS[3SG] by
translation: While he is gathering pears, a person with a goat walks by.

## Lines

- transcription: given to you; copy it exactly (Cyrillic, capitals and commas as given, no final full stop).
- segmentation: the same words, with `-` between morphemes. Removing every `-` must give back the transcription
  word exactly, including capitals and attached punctuation (`сырыт-таҕ-ын-а,`). Do not change any letter.
- glosses: one gloss word per word, one gloss per morpheme, joined with `-`. No punctuation in the gloss line.
  - Stems: English, lowercase; several English words joined with `_` (`old_man`, `in_the_morning`).
  - Affixes: uppercase labels from the inventory below; a fused affix gets one label with `.` between its parts
    (`POSS.3SG.DAT`).
  - A zero 3rd person singular on a finite verb is shown in brackets on the tense label: `PRS[3SG]`, `PST[3SG]`,
    `PST.REC[3SG]`, `FUT[3SG]`. Overt person endings are their own morpheme (`бар-ар-бын` go-PRS-1SG).
  - Unanalysable words (adverbs, postpositions, pronouns, particles, lexicalised forms) are not segmented and get
    an English gloss (`Сарсыарда` in_the_morning, `аттынан` by, `Ол` that). Particles with a clear grammatical
    function may take a label instead (`эбит` EVID, `-ый`/`-ий` Q, `буолбатах` NEG.COP).
  - Russian loans are Sakha words and are segmented like them (`бырабыыталыстыба-та` government-POSS.3SG).
    English or Russian words in a foreign spelling are glossed in English and not segmented (`goat` goat).
  - Proper names: segment off Sakha suffixes, gloss the name stem as itself in Latin letters
    (`Дьокуускай-га` Yakutsk-DAT, `Мария-ны` Maria-ACC).
- translation: natural English. Keep a given English translation; if only Russian is given, translate it.
- ok: false only if the sentence is not Sakha (mostly Russian), garbled, or a heading/list rather than language.

Segment inflection fully; segment derivation only where it is transparent and productive (PROPR `-лаах`,
`-та суох` is two words, AG `-сыт`, VBZ `-лаа-`, NMLZ `-ыы`, CAUS, PASS, RECP, REFL, DIM). Lexicalised
derivatives (`оҕонньор` old_man, `кырдьаҕас` old) stay whole. Suffix vowels and initial consonants change by
harmony and assimilation (-лар/-тар/-дар/-нар, -га/-ка/-ҕа/-хэ/-гэр, -быт/-пит/-мит); the gloss does not change.

## Label inventory

Nominal:
- PL plural (-лар etc.)
- ACC (-ы, -ны, after possessive -н as in `-ты-н`), PART partitive (-та, -да), DAT (-га, -ка, -ҕа),
  ABL (-ттан, -тан), INS (-нан, -ынан), COM (-лыын), COMP comparative (-таҕар), LOC only for the `-а` after a person
  marker in COND2 forms, as in dev. Nominative is unmarked: no label, no empty morpheme.
- POSS.1SG (-м), POSS.2SG (-ҥ), POSS.3SG (-а, -та, -ыта), POSS.1PL (-быт), POSS.2PL (-гыт), POSS.3PL (-лара).
  Possessive and case are separate morphemes (`гурууса-ты-н` POSS.3SG-ACC, `-ыт-тан` POSS.3SG-ABL), except the
  fused 3rd person dative `-гар/-гэр/-ыгар` = POSS.3SG.DAT, as in dev, and the fused 2SG/1SG datives
  `-гар` after -ҥ/-м when inseparable (`-ңар` POSS.2SG.DAT).
- predicative person on nouns/adjectives: 1SG (-бын), 2SG (-ҕын), 1PL (-быт), 2PL (-ҕыт), 3PL (-лар); 3SG unmarked.
- PROPR (-лаах 'having'; -та суох 'without' is two words, `суох` glossed not), AG (-сыт/-чыт),
  DIM (-чаан, -каан), ADJZ (-тааҕы), ORD (-ис ordinal), ADV (-лыы manner/language: `саха-лыы` Sakha-ADV).

Verbal:
- Tense/aspect: PRS (aorist/present -ар, -ыыр), PST (perfect/past -быт, as in dev), PST.REC (recent past -та/-да/
  -на/-ла), PST.HAB (-ааччы), FUT (-ыа, -ыах), PROG is analytic (CVB.SIM + сыт- 'lie', тур- 'stand', олор- 'sit'):
  gloss the auxiliary lexically (`сырыт-` walk, as in dev).
- Person on verbs: 1SG (-бын, -м after PST.REC), 2SG (-ҕын, -ҥ), 1PL (-быт, -бит), 2PL (-ҕыт, -ҥ), 3PL (-лар);
  3SG zero, written in brackets on the tense label.
- Negation: NEG (-ба-), NEG.PRS (-бат), NEG.PST (-бата), NEG.FUT (-ымыа).
- Mood: IMP (2SG bare stem: no label; 2PL -ҥ: IMP.2PL), IMP.3 (-ыннын), HORT (-ыах 1PL), OPT (-ыах + person),
  COND (-тар conditional), COND2 (-таҕ- in `-таҕына`, then 3SG-LOC as in dev), NEC (-ыахтаах must).
- Participles: PTCP.PRS (-ар), PTCP.PST (-быт), PTCP.FUT (-ыах), PTCP.NEG (-бат), PTCP.HAB (-ааччы).
  A participle that directly modifies a noun is glossed like the finite form, as in dev (`сиэп-пит киһи`
  lead-PST[3SG] person); use PTCP.* only when the form is nominalised and itself takes case, plural or possession
  (`кэл-бит-и-н` come-PTCP.PST-POSS.3SG-ACC).
- Converbs: CVB.SEQ (-ан, -ын), CVB.SIM (-а, -ы), CVB.PURP (-аары), CVB.NEG (-бакка), CVB.ANT (-аат 'as soon as'),
  CVB.TERM (-ыахха диэри is two words), CVB.COND (-тар).
- Voice/derivation: CAUS (-т-, -тар-, -ар-, -ыар-), PASS (-ылын-, -лын-, -ыллыбыт), REFL (-ын-), RECP (-ыс-, -с-),
  VBZ (-лаа-, -ар- from nouns), NMLZ (-ыы, -ыы-тэ), INCH (-ый-, -ар-).
- Q (question particle -ый/-ий/-уй/-үй on the last word; `дуо` Q as a separate word), EVID (`эбит`), CNTR (`ээт`),
  EMPH (`да` when emphatic; `да` 'also/even' otherwise), COP (`буол-` is glossed 'be'), NEG.COP (`суох` not/no,
  `буолбатах`).

Allowed labels (do not invent others):
PL ACC PART DAT ABL INS COM COMP LOC POSS.1SG POSS.2SG POSS.3SG POSS.1PL POSS.2PL POSS.3PL POSS.3SG.DAT
POSS.1SG.DAT POSS.2SG.DAT POSS.3PL.DAT 1SG 2SG 3SG 1PL 2PL 3PL PROPR AG DIM ADJZ ORD ADV
PRS PST PST.REC PST.HAB FUT NEG NEG.PRS NEG.PST NEG.FUT IMP.2PL IMP.3 HORT OPT COND COND2 NEC
PTCP.PRS PTCP.PST PTCP.FUT PTCP.NEG PTCP.HAB CVB.SEQ CVB.SIM CVB.PURP CVB.NEG CVB.ANT CVB.COND
CAUS PASS REFL RECP VBZ NMLZ INCH Q EVID CNTR EMPH NEG.COP
plus any of the tense labels with `[3SG]` (PRS[3SG], PST[3SG], PST.REC[3SG], FUT[3SG], NEG.PRS[3SG],
NEG.PST[3SG], PST.HAB[3SG]).

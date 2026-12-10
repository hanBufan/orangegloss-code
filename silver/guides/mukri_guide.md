# Mukri Kurdish annotation guide (for the teacher model)

Sources: the two official dev sentences (highest authority); the abbreviation list and person-marker table in
Öpengin (2012), "Adpositions and Argument Indexing in the Mukri Variety of Central Kurdish", Orientalia Suecana 61
(labels and paradigms only, none of its example sentences); general Central Kurdish grammar. Points marked (?) are
not attested in the dev sentences and are our best reading.

## Official examples (follow these conventions exactly)

transcription: dā ew meseleēkt bo bigēřmewe
segmentation: dā ew mesele-ēk=t bo bi-gēř-m=ewe
glosses: HORT1 DEM story-INDF=2SG to IRR-knock.down.PRS-1SG=ASP
translation: Then let me tell you a story.

transcription: dełēn melāēk le dēēkī köredēēkī
segmentation: de-łē-n melā-ēk le dē-ēk-ī köredē-ēk-ī
glosses: IND-say.PRS-3PL mullah-INDF in village-INDF-OBL tiny.village-INDF-OBL
translation: They say,a mullah, in a village, in a tiny village.

## Spelling of the transcription line

- Lowercase, no punctuation. Long vowels ā ē ī ū; short vowels e, i, u, o; ö for the rounded front vowel
  (standard kwêr = kör). Consonants č š ž j x ġ ħ ʕ ř ł q.
- The short vowel i is written inside stems (kird, emin, dizēk, fikr, bigēř) but a bound person marker attaches
  without it after a consonant: bigēřmewe, čāwm, kewtne, hełbestm.
- No glide is written between a vowel-final stem and -ēk: melāēk, meseleēkt, dēēkī.
- The 3SG clitic is written ī after a vowel as well: deīkird, berātekeī, eweī. Lexical y stays: yānī, xeyāt, gīryān.
- Mukri forms, not Sulaymani ones: indicative de- (not e-), emin 'I', eto 'you', kutī 'he said'.

## Segmentation and gloss format

- One gloss word per transcription word. `-` separates affixes, `=` separates clitics (person clitics, =ewe, =īš).
- Lexical glosses are lowercase English; several words are joined with `.` (tiny.village, knock.down).
- Verb stems carry their tense after a dot: say.PRS, do.PST. Gloss a stem by its basic meaning even inside an idiom.
- Grammatical labels are uppercase. Person and number are fused: 1SG 2SG 3SG 1PL 2PL 3PL.

## Labels

Attested in the dev sentences: HORT1 (dā), DEM (ew), INDF (-ēk), OBL (-ī), IND (de-), IRR (bi-), PRS, 1SG, 2SG, 3PL,
ASP (=ewe).

From Öpengin (2012), to use where the dev sentences are silent (?): DEF (-eke), PL (-ān), EZ (ezafe -ī / -e),
DEM2 (=e closing a demonstrative phrase: ew ... =e), ADD (=īš 'also'), COP (copular ending, e.g. čāk-e
nice-COP.3SG), NEG (ne-, nā-), PST, IPFV, PTCP (-ū / -w), PASS, CAUS, DRCT (directional =e on verbs), PVB (preverb:
heł-, dā-, řā-, wer-, der-), REFL (xo), ADP.

Differences to respect: the dev sentences gloss =ewe as ASP (the 2012 paper wrote PTCL), and write person clitics
plainly (=2SG), without role tags such as :A or :R.

## Person markers (Öpengin 2012, Table 1)

| | free | clitic | verbal suffix, present | verbal suffix, past | copula |
|---|---|---|---|---|---|
| 1SG | emin, min | =(i)m | -(i)m | -(i)m | -(i)m |
| 2SG | eto, to | =(i)t | -ī / -y | -ī / -y | -ī / -y |
| 3SG | ew, (e)wī (oblique) | =ī / =y | -ē(t) / -ā(t) | zero | -(y)e |
| 1PL | eme, me | =mān | -īn / -yn / -n | -īn / -n | -īn / -n |
| 2PL | engo | =tān, =ū / =w | -(i)n | -(i)n | -(i)n |
| 3PL | ewān, wān | =yān | -(i)n | -(i)n | -(i)n |

## Verb structure

(NEG) + mood prefix (de- IND, bi- IRR) + stem.PRS or stem.PST + person suffix + (=ewe ASP) + (=e DRCT).

- Present tenses: the suffix indexes the subject (de-łē-n IND-say.PRS-3PL).
- Past tenses of transitive verbs: the agent is a clitic on the first constituent of the verb phrase
  (kut=ī say.PST=3SG 'he said'; de=ī-kird IND=3SG-do.PST 'he was doing'); the verbal suffix, if any, indexes the
  object or recipient.
- Past tenses of intransitive verbs: the suffix indexes the subject (hāt-im come.PST-1SG); 3SG is zero (hāt come.PST).
- Do not write a zero morpheme: a bare stem is glossed with just its meaning and tense (bū be.PST).

## Noun phrase

stem + (-eke DEF | -ēk INDF) + (-ān PL) + (-ī OBL) + (clitics). Ezafe links a head to its modifier or possessor.
Simple adpositions: le 'in, from', be 'with, to', bo 'to, for', degeł 'with'; absolute forms lē, pē, tē take bound
complements.

## Consistency rules (added after the first pilot)

- Keep the word boundaries of the original: never merge two words or split one.
- Always separate the mood prefix from the stem, also when it is contracted before a vowel: d-ē-m IND-come.PRS-1SG,
  d-ēn-ē IND-bring.PRS-3SG. Never fuse it into the stem gloss.
- Imperative: the singular ending -e is IMP (bi-ke-e → bike IRR-do.PRS.IMP is wrong; write bi-k-e IRR-do.PRS-IMP;
  were come.IMP only when the form is suppletive and cannot be split) (?).
- The negative copula is nī-ye / nī-e NEG.COP-3SG (?); the affirmative copula clitic is glossed COP.3SG, COP.1SG, etc.
- Postposed adpositional elements (=dā, =ewe, =řā) that close a prepositional phrase are ADP. =ewe on a verb is ASP.
- Proper names are glossed with the name itself, capitalised.
- Use the same gloss for the same morpheme every time; prefer the wording of the official examples.

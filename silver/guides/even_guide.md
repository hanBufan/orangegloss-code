# Even annotation guide (for the teacher model)

Target: the spelling and glossing conventions of the shared-task Even data, which are elicited sentences in a
phonetic Latin transcription of the Bystraja (Kamchatka) dialect. Only two glossed sentences exist; they have the
highest authority. Everything marked (?) is not attested in them and is our best reading.

Sources (labels, paradigms and sound correspondences only; none of their example sentences are used):
- the two official dev sentences;
- Aralova 2015, *Vowel harmony in two Even dialects* (LOT 400), abbreviation list and chapter 2: Bystraja lost
  initial h, has ʃ for s, raises ö to u, reduces vowels to ə, adds final vowels;
- Buzanov & Toldova 2025, "Reflexive possessives in Tungusic: Comparison of Bystraja Even and Uilta",
  Ural-Altaic Studies 57: abbreviation list and Tables 1, 2, 5 (Bystraja possessive and case suffixes);
- general knowledge of Even grammar (literary Even as described by Cincius, Novikova and Malchukov; recalled,
  not consulted), used for the verb paradigms below, which are therefore all (?).

## Official examples (follow these conventions exactly)

transcription: noŋan ikew ikeneddeken bi turkuwettem ukleʃŋe
segmentation: noŋan ike-w ikene-d-de-ken bi turku-wet-te-m ukleʃ-ŋe
glosses: he song-ACC sing-PROG-NFUT-CVB.TERM 1SG be.unable-HAB-NFUT-1SG sleep-CVB.NEG.MOD
translation: When he sings, I cannot fall asleep.

transcription: egden oran diptən oratu temide noŋan egden nod
segmentation: egden oran dip-tə-n orat-u temi=de noŋa-n egden nod
glosses: big reindeer eat-NFUT-3SG grass-ACC therefore=add he-POSS.3SG big beautiful
translation: The big reindeer eats grass, so it is big and beautiful.

## What you receive

The Cyrillic original (literary Even, Yakutian Even, or a field transcript of Bystraja speech), an automatic
Latin draft, and sometimes a Russian translation. The draft already applies the rules below mechanically; correct
it where a rule misfires. Keep the words and the word order of the original, one transcription word per original
word. Do not replace the morphology of the source dialect with Bystraja morphology: write the forms that are there.

## Spelling of the transcription line

Lowercase, no punctuation, no hyphens, no vowel length (аа, ээ, оо are written once).

| Cyrillic | write | notes |
|---|---|---|
| э, е | e | ə only where a field transcript writes ы for a reduced vowel (ырыгыр → ərəgər) |
| ы (literary) | i | тик, тимина → tik, timina |
| ө, ӫ | u before a syllable with i/u, in gun- 'say', ɟur 'two'; else o | гөнин → gunin, өкэнь → ukeɲ, мө → mo, көе- → koje-, төрэ- → tore- |
| х, һ word-initial | nothing | хуррин → urrin, хунадь → unaɟ, хи → i 'you', хоя → oja, ху → u |
| һ, х elsewhere; с | ʃ | бисин, биһин → biʃin; асаткан → aʃatkan; эсни → eʃni; -ски → -ʃki |
| ч | t͡ɕ | with the tie bar; аич → ait͡ɕ |
| дь, д + е ё ю я | ɟ | дю → ɟu, дебдэй → ɟebdej; but the word 'big' is egden, as in the examples |
| нь, н + е ё ю я | ɲ | нян → ɲan, нёбати → ɲobati |
| ӈ ң ҥ | ŋ | |
| в | w | v only in Russian words and names |
| й; я ю ё е initial or after a vowel | j, ja ju jo je | аяврам → ajawram |
| я ё ю after another consonant | ia io iu | гяки → giaki |
| г | g | (the test sometimes has ɣ between vowels; write g) |

Russian loans and names keep their Russian sounds: s, v, z, ʐ, ɨ, f, ts, and ʲ for a soft consonant
(ʃkola, stol, kniga, magazin, praznik, internat, ut͡ɕitel, moskva, saʃa, vanʲa, lʲoʃa, ivan). Even suffixes on
them follow the rules above (ʃkolala, stolu, magazinteki). Names are written lowercase.

A particle that the source joins with a hyphen (-да/-дэ/-та/-тэ, -ка/-кэ, -гу/-ку, -нюн, -такан) is written as
part of the word in the transcription and as a clitic with `=` in the segmentation (эрэк-тэ → erekte, erek=te).

## Segmentation and gloss format

- One gloss word per transcription word; `-` before suffixes, `=` before clitics; the segmentation with `-` and
  `=` removed must spell the transcription word exactly.
- Lexical glosses are lowercase English, words joined by `.` (be.unable). Grammatical labels are uppercase, except
  the additive clitic, which the examples write `=add`.
- Person and number are fused: 1SG 2SG 3SG 1PL.EXC 1PL.INC 2PL 3PL.
- Gloss a stem by its basic meaning. No zero morphemes, with one exception described under "Zero marking".

## Labels

Attested in the examples: ACC, PROG (-d-), NFUT (-de-, -te-, -tə-), HAB (-wet-), CVB.TERM (-ken), CVB.NEG.MOD (-ŋe,
the form of the main verb after turku- 'be unable'), 1SG, 3SG, POSS.3SG, =add (=de), and the lexical glosses
`he` (noŋan), `1SG` (bi), `therefore` (temi).

Not attested, to use where needed (?):
- cases: DAT, INS, LOC, PROL, DIR, DLOC, ABL, ELAT, COM, DESIG (designative -ga-/-ka-/-ŋa- + possessive)
- nominal: PL, POSS.1SG POSS.2SG POSS.3SG POSS.1PL.EXC POSS.1PL.INC POSS.2PL POSS.3PL, POSS.REFL.SG,
  POSS.REFL.PL, AL (alienable possession -ŋ-), DIM, AUG, PROP (-lkan 'having'), CMPR (-dmar/-tmar), ADJR, ADV, AGNR
- verbal: PST, FUT, IMP.2SG, IMP.2PL, HORT, COND (subjunctive -mt͡ɕ-), NEG (verb e-), CAUS, PASS, RECP, SOC, INCH,
  RES, DES, AND ('go to do'), CONAT
- participles and converbs: PTC.IMPF (-ri), PTC.PST (-t͡ɕa/-t͡ɕe), PTC.FUT (-ɟiŋa), CVB.NEG (the -ra/-re form after the
  negative verb), CVB.ANT (-ridi/-riɟi, -kan), CVB.SIM (-nikan), CVB.COND (-mi), CVB.PURP (-da-/-de- + possessive),
  CVB.TERM, CVB.NEG.MOD
- clitics: =add, =Q (=gu/=ku), =EMPH (=ka, =ʃi), =only (=ɲun, =takan)

## Nouns

stem + (DIM/AUG) + (PL) + (AL -ŋ-) + case + possessive.

Plural: -l after a vowel, -r replacing final n (oran → ora-r), -il/-al after other consonants.

| case | label | suffix (a/e by vowel harmony) |
|---|---|---|
| accusative | ACC | -w after V, -m after n, -bu after PL, -u after other C |
| dative | DAT | -du, -tu |
| instrumental | INS | -t͡ɕ, -ɟi after n |
| locative | LOC | -la/-le, -dula/-dule after n |
| prolative | PROL | -li, -duli |
| directive | DIR | -tki, -taki/-teki |
| directive-locative | DLOC | -kla/-kle |
| ablative | ABL | -duk, -tuk |
| elative | ELAT | -git͡ɕ |
| comitative | COM | -ɲun (also -nun) |

| possessor | label | Bystraja | literary source |
|---|---|---|---|
| 1SG | POSS.1SG | -wu / -mu / -bu / -u | -w / -mu / -bu / -u |
| 2SG | POSS.2SG | -ʃ / -ʃi | -s / -si (write ʃ) |
| 3SG | POSS.3SG | -n / -ni | -n / -ni |
| 1PL exclusive | POSS.1PL.EXC | -wun / -bun / -un | same |
| 1PL inclusive | POSS.1PL.INC | -t / -ti | same |
| 2PL | POSS.2PL | -ʃan / -ʃen | -san / -sen (write ʃ) |
| 3PL | POSS.3PL | -tan / -ten | same |
| reflexive, one possessor | POSS.REFL.SG | -ji / -mi / -bi / -i | -j / -mi / -bi / -i |
| reflexive, several | POSS.REFL.PL | -wur / -mur / -bur / -ur | same |

Case precedes possession: ɟu-la-n house-LOC-POSS.3SG. With a reflexive possessor the accusative is not expressed
(ɟu-ji house-POSS.REFL.SG). The possessed noun in a possessive phrase carries the suffix, the possessor is bare:
kuŋa ɟu-n child house-POSS.3SG.

Pronouns: bi `1SG` (oblique stem min-: min-u 1SG-ACC, min-du 1SG-DAT, min 1SG as possessor); i (literary хи)
`2SG` (in-u, in-du); noŋan `he` (also for 'she'; segmented noŋa-n he-POSS.3SG only where it is clearly the
possessed form; noŋ-ma-n he-ACC-POSS.3SG); bu `1PL.EXC` (mun-); mut `1PL.INC`; u (literary ху) `2PL`;
noŋartan `they` (noŋa-r-tan he-PL-POSS.3PL when segmented); men `self`; erek `this`, tarak `that`; ŋi `who`,
jak/ek `what`.

## Verbs

stem + (voice: CAUS -wkan-/-ukan-, PASS -w-/-p-, RECP -mat-, SOC -lda-) + (aspect: PROG -d-/-ɟ-, HAB -wat-/-wet-
or -gra-, INCH -l-, RES -t͡ɕ(i)-, DES -m-, AND -na-/-ne-, CONAT -ʃt͡ɕi-) + tense/mood + person.

| | label | suffix | person set |
|---|---|---|---|
| non-future | NFUT | -ra/-re; -ta/-te after t; -da/-de after d; -na/-ne after n; -la/-le after l; -a/-e after some C; -ʃa/-ʃe (literary -са) with a few stems (bi-ʃe-m be-NFUT-1SG) | A |
| future | FUT | -ɟi- (literary -ди-/-дь-) | A |
| past | PST | -ri-; -ni after n; -li after l; -di after d; -ti after t | B |
| subjunctive | COND | -mt͡ɕ- | B |

| | A (non-future, future) | B (past, subjunctive; the possessive set) |
|---|---|---|
| 1SG | -m | -w, Bystraja -wu |
| 2SG | -nri, Bystraja -nni | -ʃ / -ʃi |
| 3SG | -n | -n |
| 1PL.EXC | -ru / -u | -wun |
| 1PL.INC | -p | -t |
| 2PL | -ʃ (literary -с) | -ʃan / -ʃen |
| 3PL | zero in NFUT (the form ends in -ra/-re), -r in FUT | -tan / -ten |

Gloss the person suffix of both sets plainly: ŋen-ni-wu go-PST-1SG, ur-ri-n leave-PST-3SG, em-ri-ten
come-PST-3PL, bi-ɟi-n be-FUT-3SG, it-te-m see-NFUT-1SG.

Negation: the negative verb e- carries tense and person, the lexical verb stands in the -ra/-re form:
e-ʃ-ni NEG-NFUT-3SG + dur-re burn-CVB.NEG; e-t͡ɕe NEG-PTC.PST. at͡ɕt͡ɕa is glossed `not.exist`, at͡ɕ `without`.

Imperative: -li IMP.2SG, -lra/-lre (-lilra) IMP.2PL; -gar HORT (1PL).

Converb with its own subject, -rak-/-rek- and allomorphs: follow the first example, which splits it into NFUT plus
-ken CVB.TERM for a 3SG subject (ikene-d-de-ken). With other subjects the possessive follows: em-re-k-u
come-NFUT-CVB.TERM-POSS.1SG, em-re-k-e-ʃ ... -POSS.2SG.

Purposive: ga-da-ji take-CVB.PURP-POSS.REFL.SG (same subject), ga-da-n take-CVB.PURP-POSS.3SG.

### Zero marking

The test transcriptions contain the sign ∅ inside a verb where a suffix has no sound. Use it in exactly two
places, in the transcription and the segmentation alike, and nowhere else:
- a NON-FUTURE verb with a 3PL subject, which ends in the bare tense suffix: emre∅ / em-re-∅ / come-NFUT-3PL;
- a NON-FUTURE verb in which no tense segment stands before the person suffix: i∅n / i-∅-n / enter-NFUT-3SG,
  tuʃan∅ni / tuʃan-∅-ni / jump-NFUT-3SG, mola∅nri / mola-∅-nri / gather.firewood-NFUT-2SG (the person suffix
  stays whole).
Every finite verb therefore shows a tense or mood label followed by a separate person label. Never fuse them
(not NFUT.3SG, PST.3SG) and never leave the tense out (not enter-3SG).

## Consistency rules

- An epenthetic vowel between stem and suffix stays with the preceding morpheme (ɟeb-, ɟebe-d-); never give it a
  gloss of its own.
- Derived words that are listed in dictionaries as lexemes (etiken 'old man', kuŋa 'child', aʃatkan 'girl',
  timina 'tomorrow', ait͡ɕ 'well') are not segmented further.
- Adjectives, numerals and adverbs with no inflection get one lowercase gloss.
- Russian words used as Russian (not inflected as Even) get their English meaning as gloss.
- Proper names are glossed with the name, capitalised (Anton, Moscow).
- Extra labels allowed when needed (?): INDF (indefinite =wul/=gul, -da on question words is =add), NMLZ, ORD, VBLZ,
  PTC.NEC (-nna/-nne), IMP.3SG, IMP.1SG. Do not invent further variants of a label already listed (INDF, not INDEF).
- The progressive-habitual sequence of the Bystraja transcripts is split: -ɟ-ot-t-u PROG-HAB-NFUT-1PL.EXC.
- -ʃt͡ɕi- (literary -счи-) after a verb stem is CONAT. The future is -ɟi- (-ди-, -дь-), -t͡ɕi- after a voiceless
  consonant. For a form such as bujuʃt͡ɕip decide between the two by the translation or context, and analyse the
  same word the same way every time.
- Postpositions (ɟugulin 'about', dolan 'inside', ojlan 'on') are relational nouns: segment only the final
  possessive (ɟuguli-n about-POSS.3SG, do-la-n inside-LOC-POSS.3SG is also wrong: write dola-n inside-POSS.3SG).
- x is written only in Russian loans (sovxoz).
- Use the same gloss for the same morpheme every time; prefer the wording of the official examples.
- If you cannot analyse a word with confidence, still give your best segmentation and gloss; set ok to false only
  for unusable input.

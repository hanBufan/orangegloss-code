# Gitksan glossing guide (silver annotation)

Dev-check variant: written from PolyGloss train ONLY (every morpheme-label pair that is attested only in the
phase_1 dev sentences has been removed, so the dev check is not helped by it). It records the
conventions of that gold; it is not a grammar. Where the guide and the `sigmorphon_st` examples disagree, the
examples win.

## Lines

- transcription: Hindle-Rigsby practical orthography. Uvulars are underlined with U+0332: `g̲ k̲ x̲`
  (`g̲an`, `g̲oohl`, `nox̲`, `lax̲`, `xseek̲`, `hasak̲`). Glottalisation and glottal stop are a straight
  apostrophe (`'nii'y`, `t'aa`, `ts'im`, `gya'a`). The lateral fricative is `hl`. Long vowels are doubled.
  Punctuation marks are separate tokens (`... wilp xseek̲ .`).
- segmentation: one word per transcription word, **punctuation tokens dropped**, quotation marks dropped.
  Lowercase, except proper names. Morphemes are given in their underlying shape, so the segmentation need not
  spell the surface word: `wihl` -> `wil-hl`, `wili'y` -> `wil-'y`,
  `bagu'm` -> `bakw-'m`, `hahla'lsdi'y` -> `hahla'lst-'y` (voicing of stops before vowels and epenthetic `i`/`a`
  are undone). Affixes and clitics are both joined with `-` (the gold does not use `=`).
- glosses: one gloss word per segmented word, same number of `-`-separated morphemes. Lexical glosses are
  lowercase English, several words joined by `.` (`white.person`, `go.home`, `go.out.PL`). Names are copied.

## Grammatical labels attested in the gold (morpheme -> label)

Connectives on the preceding word: `-hl` CN (common-noun connective), `-s` / `-t` PN (proper-noun connective),
`t` DM (determinate marker).
Series I (ergative clitics): `n`/`na`/`ni` 1.I, `t` 3.I.
Series II (suffixes): `-'y` 1SG.II, `-t` 3.II, `-'m` 1PL.II, `-diit` 3PL.II.
Series III (independent pronouns): `'nit` 3.III.
Clause particles: `ii` CCNJ, `g̲an` PCNJ (phrasal 'and') or REAS ('that is why'), `dim` PROSP, `yukw` IPFV,
`hlaa` INCEP, `nee` NEG, `-dii` FOC, `ji` IRR, `wil` COMP, `wil` LVB (light verb 'do, be'), `wila` MANR,
`ap` VER, `ligi` DWID, `gi` PR.EVID, `-imaa` EPIS, `'nim` DES, `-daa` SPT.
Prepositions: `g̲oo` LOC, `a` PREP, `loo` OBL (so `ahl` -> `a-hl` PREP-CN, `g̲oohl` -> `g̲oo-hl`
LOC-CN, `loo'm` -> `loo-'m` OBL-1PL.II).
Verb morphology: `-i`/`-a`/`-yi` TR (transitive vowel), `-t`/`-d` T, `-in` CAUS2, `si-` CAUS1,
`-xw`/`-txw`/`-s` PASS, `-sxw` ANTIP, `-it` SX (subject extraction), `an` AX (agent
extraction), `-xw` VAL.
Nominal morphology: `an-` NMLZ, `ha-` INS, `hli`/`hla` PART, `g̲a-` DISTR, `lip` SELF, `-xwin`/`-un`
DEM.PROX, `g̲ay` CNTR. Suppletive or reduplicated plurals are glossed on the stem:
`go.out.PL`, `take.PL`, `man.PL`.
Preverbs and locative proclitics are separate words with lexical glosses: `luu` in, `'nii` on, `xsi` out, `ts'im` in, `lax̲` on, `'wihl` around, `guxws` back.

## Source text without uvular marking (phrase books)

The health phrase books write in the Gitxsan community spelling and print **no underline at all**, so `g k x`
stand for both velars and uvulars; some apostrophes are also missing or misplaced. Restore the task spelling
in the `transcription` line only where the word is identified (from the dictionary entries supplied, the
examples, or secure knowledge of the lexicon): `gan` 'and/why' -> `g̲an`, `go'ohl` -> `g̲o'ohl`, `nox` ->
`nox̲`, `lax` -> `lax̲`, `xseek` -> `xseek̲`, `hasaga'y` -> `hasag̲a'y`, `goot` 'heart' -> `g̲oot`. Do not change
vowels or other consonants, do not add or drop words: besides the underline and apostrophes the transcription
must equal the input. If a word cannot be identified, leave it as printed.

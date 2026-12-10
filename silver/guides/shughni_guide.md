# Shughni annotation guide (for the teacher model)

Target: the conventions of the shared-task Shughni data (glottocode shug1248; Pamir, Indo-Iranian): Latin
transcription with diacritics, morpheme segmentation, English lexical glosses with uppercase grammatical labels.
Only two glossed sentences exist; they have the highest authority. Everything marked (?) is not attested in them
and is our best reading from general knowledge of Shughni grammar (pronoun and demonstrative paradigms, person
endings and clitics as described in the Shughni grammatical literature; no example sentence from any grammar,
dictionary or corpus is used here).

## Official examples (follow these conventions exactly)

transcription: Māšarden x̌āb x̌êvdoward dišīdti δod ǰoy.
segmentation: māš-ard=en x̌āb x̌êv-d-ow=ard dišīd=ti δo-d ǰoy
glosses: PRN.1PL-DAT=3PL night sleep-INF-PURP=DAT roof=SUP give-PST place
translation (official, Russian): Для ночлега нам отвели место на крыше.
translation (English): They gave us a place on the roof to sleep for the night.

transcription: Vota sabzawotga kinām ar wamxu, yāta vo pist. Tonec iku māš kartoškayat gūx̌t miloyim nasuδǰ, yāta ikdisga worvdxu.
segmentation: vo=ta sabzawot=ga kin-ām ar wam=xu yā=ta vo pis-t tonec ik=u māš kartoška=yat gūx̌t miloyim na-suδ-ǰ yā=ta ik=disga worv-d=xu
glosses: again=FUT vegetables=ADD1 do-PRS.1PL DOWN D3.F.SG.O=COORD1 D3.F.SG=FUT again cook-PRS.3SG until EMPH=D3.M.SG PRN.1PL potato=COORD2 meat soft NEG-become-PF.M.SG D3.F.SG=FUT EMPH=such boil-PRS.3SG=COORD1
translation (official, Russian): Добавляем в неё овощи, и она [ещё] готовится. Пока наши картошка и мясо не размягчилось, она [шурпа] так варится.
translation (English): We add vegetables to it again, and it cooks again. Until our potatoes and meat have become soft, it boils like that.

## What you receive and the transcription line

Each sentence comes from one of two sources:
- `wp`: Shughni Wikipedia (incubator). Its Latin spelling is already close to the target.
- `luke`: an IBT Gospel of Luke booklet (2001) in an older Latin orthography, already mapped to Unicode. It writes
  clitics and case endings after a hyphen (`Yeso-rd`, `wev-ard-i`, `gax̌t-en`, `Wi-nd`, `pirondi`).

Write the transcription as the sentence itself, keeping its words, order, capitalisation and punctuation, with
these changes only:
- remove the hyphen before a clitic or ending and write the word as one (`wev-ard-i` → `wevardi`,
  `Yeso-rd` → `Yesord`, `gax̌t-en` → `gax̌ten`), as the target does (`Māšarden`, `worvdxu`);
- keep a hyphen only inside reduplicated or compound pairs (`tūδ-mūδti`);
- spell with the target alphabet: a ā e ê i ī o u ū ů b c č d δ f g ɣ ɣ̌ h j k l m n p q r s š t θ v w x x̌ y z ž ǰ ʒ
  (θ and δ are the dental fricatives; x̌ and ɣ̌ the fronted fricatives; ů a rounded vowel).

The segmentation and gloss lines are lowercase, without punctuation, one item per transcription word (a token that
is punctuation only, such as `–`, is not a word). Removing `-` and `=` from a segmentation word must give the
transcription word lowercased, without its punctuation and hyphens.

## Segmentation and gloss format

- `-` before a suffix or after a prefix (`na-`), `=` before an enclitic or after a proclitic (`ik=`). The gloss
  word has exactly the same number of parts, joined with the same separators.
- Lexical glosses are lowercase English; several words are joined with `.` (`be.able`). Grammatical labels are
  uppercase. Pronouns and demonstratives get labels only (`PRN.1PL`, `D3.F.SG.O`), not English words.
- A stem gets its basic meaning; the present/past stem alternation of a verb is not segmented (`δo-d` give-PST is
  segmented because -d is a separable suffix; `suδ` 'become' past stem is just `become`).
- Names (people, places, languages) are glossed with their own segmented form, lowercase (`yeso` → `yeso`,
  `kanāda` → `kanāda`); endings on them are segmented and labelled as usual (`yeso-rd` → `yeso-DAT`).
- No zero morphemes.

## Labels

Attested in the examples: DAT (=ard / -ard), 3PL (=en, person clitic), INF (-d), PURP (-ow), SUP (=ti 'on'),
PST (-d/-t), FUT (=ta), ADD1 (=ga 'also'), PRS.1PL (-ām), PRS.3SG (-t/-d), DOWN (ar), COORD1 (=xu 'and'),
COORD2 (=yat 'and'), EMPH (ik=), NEG (na-), PF.M.SG (-ǰ), PRN.1PL (māš), D3.F.SG (yā), D3.F.SG.O (wam),
D3.M.SG (yu, also =u after ik=).

Not attested, use as follows (?):
- personal pronouns: wuz PRN.1SG, mu PRN.1SG.O, tu PRN.2SG, māš PRN.1PL, tama PRN.2PL; xu 'self' REFL.
- demonstratives: D1 'this (near)', D2 'that (medial)', D3 'that (far)'; gender M/F in the singular, case direct
  (no label) or oblique `.O`: yam D1.SG, dam D1.SG.O, māδ D1.PL, mev D1.PL.O; yid D2.SG, di D2.SG.O, dāδ D2.PL,
  dev D2.PL.O; yu D3.M.SG, yā D3.F.SG, wi D3.M.SG.O, wam D3.F.SG.O, wāδ D3.PL, wev D3.PL.O. Feminine oblique
  forms of D1/D2 (dama, dyd) D1.F.SG.O, D2.F.SG.O.
- person clitics on the first word of a past-tense clause: =um 1SG, =at 2SG, =i 3SG, =ām 1PL, =et 2PL, =en 3PL.
- present endings: -um PRS.1SG, -i/-ī PRS.2SG, -t/-d PRS.3SG, -ām PRS.1PL, -et PRS.2PL, -en PRS.3PL.
  Imperative: bare stem IMP is not segmented; -et on an imperative plural IMP.PL.
- perfect: -ǰ/-č PF.M.SG, PF.F.SG, PF.PL (by the agreement); -ǰin/-čin attributive PF.PTCP.
- nominal: -en/-ēn PL, -i EZ (Tajik-style izafa, `kitob-i muqadas`), -ak/-ik DIM, -um ORD (numerals, `2025um`),
  -aθ ADV (forms adverbs: `lap-aθ`, `xušrūy-aθ`), -īǰ/-ǰ AGNR (agent noun, `lův-īǰ` 'speaker').
- clitics and particles: =and LOC ('in'), =ndi/=andi LOC, =ard DAT, =ti SUP, =ga ADD1, mis ADD2 ('also, too'),
  =xu COORD1, =yat/=at COORD2, at COORD2 as a free word, =ta FUT, =o Q (question), ca REL (past relative marker),
  idi/idê COMP ('that'), na- NEG, ma- PROH, ik= EMPH.
- adpositions not attested take lexical glosses: az/as 'from', tar 'to', pi 'to', qati 'with', xez 'at', ba 'to',
  dar 'in', bayn 'between'; ar is DOWN.
- copula and existential: yast 'be', nist 'NEG.be', vud 'be.PST', sat/sut 'become.PST'; segment only real suffixes.

Allowed labels (do not invent others):
PRN.1SG PRN.1SG.O PRN.2SG PRN.1PL PRN.2PL REFL D1.SG D1.SG.O D1.F.SG.O D1.PL D1.PL.O D2.SG D2.SG.O D2.F.SG.O D2.PL
D2.PL.O D3.M.SG D3.F.SG D3.M.SG.O D3.F.SG.O D3.PL D3.PL.O 1SG 2SG 3SG 1PL 2PL 3PL PRS.1SG PRS.2SG PRS.3SG PRS.1PL
PRS.2PL PRS.3PL PST INF PURP IMP.PL PF.M.SG PF.F.SG PF.PL PF.PTCP PL EZ DIM ORD ADV AGNR LOC DAT SUP ADD1 ADD2 COORD1
COORD2 FUT Q REL COMP NEG PROH EMPH DOWN
plus any lowercase lexical gloss.

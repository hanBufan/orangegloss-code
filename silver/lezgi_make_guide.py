"""Write silver/guides/lezgi_guide.md: the hand-written convention notes below plus tables counted from the gold.

The tables are counted on the 560 gold train sentences that are NOT in the 80-sentence held-out set of
lezgi_eval.py, so the guide can be evaluated on that set without leakage.

Usage: python silver/lezgi_make_guide.py
"""
import re
from collections import Counter, defaultdict

import lezgi_common as lc

NOTES = """# Lezgi glossing conventions (derived from the gold corpus)

The corpus is transcribed speech from Lezgi speakers of Azerbaijan (Qusar area): folk tales, life stories,
interviews. It was glossed by several hands and the result is not uniform. This guide describes the majority
habits. Follow them even where a grammar of Lezgi would analyse the form differently.

## 1. Tokens and punctuation
- One gloss word per whitespace token. Punctuation tokens (`,` `.` `?` `«` `»` `»,` `».` `...` `:` `"` `—`) are
  copied unchanged into both the segmentation and the gloss line.
- Timestamps (`07 : 04`) and digits are copied unchanged.
- A token joined with `~` in the transcription (`И~вахтунда`, `сад~лагьана`) is one word: in the segmentation the
  `~` becomes `.` and the gloss is one unit, usually written in capitals with dots (`AT.THAT.TIME`, `SUDDENLY`).
- Morphemes are separated only with `-`. No `=`, no infixes, no reduplication mark.
- Russian or Azerbaijani words and names are left unsegmented and glossed with their English meaning; a proper
  name is glossed with its English spelling (`Бешир` Beshir, `Дербент` Derbent).
- Segmentation keeps the capital letter of the transcription only sometimes; lowercase is the more common choice
  for the first word of a sentence. Either is fine, the gloss line is what counts.

## 2. Segmentation is underlying, not surface
The segmented word is a stem followed by suffixes in a fixed canonical shape. It often does not spell the surface
word. Vowels of the surface suffix are normalised away:
- oblique stem marker: always `-ди` whatever the surface shows (`гадади` гада-ди, `рушаз` руш-ди-з,
  `вичин` вич-ди-н, `юлдашари` юлдаш-ар-ди, `гьуьлуьн` гьуьлун-ди-н, `вучиз` вуч-ди-з);
- dative `-з`, genitive `-н`, inessive `-е` (also for surface -а/-да: `кӀвале` кӀвал-е, `береда` бере-е),
  superessive `-л`, elative `-ай`, plural `-ар` (rarely `-ер`);
- verb suffixes: `-на`, `-зва`, `-да`, `-нва`, `-й`, `-ай`, `-з`, `-ла`, `-тӀа`, `-ч`, `-ни`, `-мир`, `-рай`.
Verb stems come in two styles, both frequent: the short surface stem (`лагьа-на`, `хьа-на`, `фе-на`, `хта-на`,
`га-на`, `лугьу-да`, `же-да`) and the masdar as citation form (`лугьун-на`, `хьун-на`, `фин-на`, `атун-на`,
`авун-на`, `лугьун-зва`, `къачун-з`). For a verb form listed in section 6 use the listed analysis; for other
verbs use the masdar style (stem in -ун / -ин) when you know the masdar, otherwise the surface stem.
Words that are not inflected, or whose inflection the corpus does not split (many adverbs, postpositions,
pronoun forms such as `за`, `чна`, `зи`, `чи`, `квез`), stay whole.

## 3. Nouns and pronouns
- Oblique marker `-ди` before a case suffix is glossed `ERG` most often, also `OBL` or `DIR` (the three are used
  for the same thing by different annotators). Use `ERG` unless the examples for that very word show another label.
  So genitive = `-ди-н` ERG-GEN, dative = `-ди-з` ERG-DAT; the ergative itself = `-ди` ERG.
- Local cases: `-е` INESS; `-е-л` INESS-SPSS or `-ди-л` OBL-SPSS (on); `-л` SPSS; `-ай` INELAT (out of) or EL;
  `-ди-к-ай` ERG-SBSS-EL (about, from under); `-хъ` POESS; `-в` AD; `-к` SBSS.
- Plural `-ар` PL precedes the oblique marker: `юлдаш-ар-ди` friend-PL-ERG.
- `-ни` on any word: `FOC` (also, and). `Q` only when it marks a yes/no question; `AND` is rare.
- Personal pronouns are glossed as fused units in lowercase: `зун` 1sg.abs, `за` 1sg.ERG, `зи` 1sg.gen,
  `заз` за-з 1sg.ERG-DAT, `чун` 1pl.abs, `чна` 1pl.erg, `чи` 1pl.gen, `чаз` чи-з 1pl.gen-DAT, `вун` 2sg.abs,
  `вуна` вун-ди 2sg.abs-ERG, `ви` 2sg.gen, `ваз` ва-з 2sg-DAT, `квез` 2pl.dat. Dialect forms: `зу` my, `жи` our.
- Demonstratives: `и` this, `а` that, `гьа` that,.the.same, `им` he / this, `ам` it, `ибур` these,
  `ида` her / he (ergative of `им`), `вич` himself.

## 4. Verbs
- `-на`: `AOR` when the verb is the main (last) verb of its clause or sentence, `AOC` when it is a converb followed
  by another verb in the same clause chain (`къачун-на фин-на` take-AOC go-AOR). `AOR` is three times as frequent.
- `-да`: `ENT` (narrative present / habitual, the usual label, e.g. `лугьу-да` say-ENT); `FUT` only for clear
  future reference.
- `-зва` IMPF, `-нва` PERF, `-зва-й` IMPF-PST, `-нва-й` PERF-PTP, `-на-ч` AOR-NEG, `-зва-ч` IMPF-NEG, `-ч` NEG.
- `-й` after a verb or copula stem: `PST` (finite) or `PTP` (before a noun); `-ай` AOP (aorist participle);
  `-ай-ла` AOP-TEMP or `-й-ла` PST-TEMP (when ...); `-ай-ди` AOP-SBST; `-да-ай` ENT-AOP (future participle).
- `-з`: `INF` on a verb before another verb, `IMC` for the simultaneous converb; the noun dative is `DAT`.
- `-тӀа` COND, `-ла` TEMP, `-н` HORT (let us) or MSD, `-мир` PROH, `-рай` OPT, `-вал` PURP, `-нмаз` IMMANT.
- Imperatives are not segmented; the gloss is fused: `вач` go.IMPV, `къачу` take.IMPV, `це` order.IMPV.
- Copulas and existentials: `я` was (the corpus glosses the present copula this way), `тир` was, `туш` cop.NEG,
  `ава` cop / is, `авай` ава-й is-PTP, `авач` ава-ч is-NEG, `ама` still.be,.remain, `амач` ама-ч.
- `хьун`: `хьана` хьа-на happened-AOR or хьун-на be-AOR; `жеда` же-да be-ENT; `хьанва` хьа-нва happened-PERF.
- Quotative frames repeat: `лагьана` лагьа-на say-AOR, `лугьуда` лугьу-да say-ENT.

## 5. Stem glosses
- Lowercase English, the plain dictionary meaning, several words joined with `.`; a comma inside a gloss is followed
  by a dot (`make,.do`, `that,.the.same`, `still.be,.remain`).
- Reuse the gloss the corpus already uses for a stem (section 6 and the examples), even if a better translation
  exists in context (`кьил` is `chapter` more often than `head`; `пара` very; `сонра` after; `бес` but; `ки` that;
  `хьи` that; `ма` you.know; `мад` more; `са` one).
- When a word is left whole although it is inflected, the gloss fuses the meaning with a lowercase relation word:
  `гъиляй` arm.from, `чӀавуз` time.in, `ламрал` donkey.on.
"""


def tables(pool):
    lab, suf, chain, wf = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for r in pool.itertuples():
        t, s, g = r.transcription.split(), r.segmentation.split(), r.glosses.split()
        if not (len(t) == len(s) == len(g)):
            continue
        for tw, sw, gw in zip(t, s, g):
            if not re.search(r"\w", tw):
                continue
            wf[tw.lower().replace("ӏ", "Ӏ")][(sw, gw)] += 1
            sm, gm = sw.split("-"), gw.split("-")
            if len(sm) != len(gm):
                continue
            for a, b in zip(sm[1:], gm[1:]):
                lab[b] += 1
                suf[b][a] += 1
            if len(gm) > 1:
                chain["-".join(gm[1:])][f"{tw} = {sw} = {gw}"] += 1
    out = ["## 6. Tables counted from the gold\n", "### 6.1 Grammatical labels (suffix position), with frequency and shapes\n",
           "| label | n | suffix shapes |", "|---|---|---|"]
    for b, n in lab.most_common():
        if n < 2:
            continue
        out.append(f"| {b} | {n} | {', '.join('-' + a + ' (' + str(k) + ')' for a, k in suf[b].most_common(3))} |")
    out += ["", "### 6.2 Suffix chains (labels after the stem), most frequent first\n", "| chain | n | example |", "|---|---|---|"]
    for c, ex in sorted(chain.items(), key=lambda x: -sum(x[1].values())):
        n = sum(ex.values())
        if n < 4:
            continue
        out.append(f"| {c} | {n} | {ex.most_common(1)[0][0]} |")
    out += ["", "### 6.3 Frequent word forms and their most common analysis\n",
            "Form = segmentation = gloss (times this analysis was used / times the form occurs). Use these as given.\n"]
    for w, c in sorted(wf.items(), key=lambda x: -sum(x[1].values())):
        n = sum(c.values())
        if n < 3:
            continue
        (sw, gw), k = c.most_common(1)[0]
        out.append(f"- {w} = {sw} = {gw} ({k}/{n})")
    return "\n".join(out) + "\n"


def main():
    pool, _ = lc.gold()
    lc.GUIDE.parent.mkdir(parents=True, exist_ok=True)
    lc.GUIDE.write_text(NOTES + "\n" + tables(pool))
    print("written", lc.GUIDE, len(lc.GUIDE.read_text()), "chars")


if __name__ == "__main__":
    main()

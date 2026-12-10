# Lezgi glossing conventions (derived from the gold corpus)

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

## 6. Tables counted from the gold

### 6.1 Grammatical labels (suffix position), with frequency and shapes

| label | n | suffix shapes |
|---|---|---|
| AOR | 346 | -на (346) |
| ERG | 264 | -ди (264) |
| DAT | 252 | -з (252) |
| FOC | 138 | -ни (138) |
| GEN | 137 | -н (137) |
| INESS | 135 | -е (135) |
| ENT | 133 | -да (133) |
| AOC | 127 | -на (127) |
| OBL | 124 | -ди (124) |
| PL | 115 | -ар (105), -ер (10) |
| IMPF | 105 | -зва (105) |
| DIR | 90 | -ди (90) |
| AOP | 69 | -ай (67), -ар (2) |
| SPSS | 68 | -л (68) |
| PST | 67 | -й (67) |
| PERF | 56 | -нва (56) |
| NEG | 42 | -ч (35), -ш (7) |
| EL | 39 | -ай (39) |
| PTP | 38 | -й (38) |
| FUT | 37 | -да (37) |
| TEMP | 32 | -ла (32) |
| POESS | 29 | -хъ (29) |
| COND | 27 | -тӀа (27) |
| Q | 27 | -ни (27) |
| AD | 27 | -в (27) |
| SBST | 26 | -ди (26) |
| INELAT | 25 | -ай (25) |
| INF | 22 | -з (22) |
| SBSS | 16 | -к (16) |
| HORT | 13 | -н (13) |
| AND | 9 | -ни (9) |
| ABS.PL | 9 | -бур (9) |
| MSD | 8 | -н (8) |
| PROH | 8 | -мир (8) |
| PURP | 7 | -вал (7) |
| IMC | 7 | -з (7) |
| SUB | 7 | -к (7) |
| SUPER | 6 | -л (6) |
| ADESS | 5 | -в (5) |
| IMMANT | 4 | -нмаз (3), -валди (1) |
| ABS | 4 | -м (4) |
| NEG.PST | 3 | -чир (3) |
| OPT | 3 | -рай (3) |
| .NESS | 2 | -вил (2) |
| UNK | 2 | -зу (2) |

### 6.2 Suffix chains (labels after the stem), most frequent first

| chain | n | example |
|---|---|---|
| AOR | 330 | лагьана = лагьа-на = say-AOR |
| AOC | 120 | лагьана = лугьун-на = say-AOC |
| DAT | 108 | заз = за-з = 1sg.ERG-DAT |
| ENT | 107 | лугьуда = лугьу-да = say-ENT |
| INESS | 103 | береда = бере-е = time-INESS |
| FOC | 86 | зунни = зун-ни = 1sg.abs-FOC |
| ERG | 85 | гадади = гада-ди = boy-ERG |
| IMPF | 73 | лугьузва = лугьун-зва = say-IMPF |
| PL | 55 | гевгьерар = гевгьерар-ар = pearls-PL |
| ERG-DAT | 46 | тӀварчиз = тӀвар-ди-з = name-ERG-DAT |
| ERG-GEN | 44 | вичин = вич-ди-н = himself-ERG-GEN |
| OBL-GEN | 41 | гьуьлуьн = гьуьлун-ди-н = sea-OBL-GEN |
| PERF | 37 | хьанва = хьа-нва = happened-PERF |
| OBL-DAT | 37 | кӀвализ = кӀвал-ди-з = house-OBL-DAT |
| DIR-DAT | 31 | вилаятдиз = вилаятда-ди-з = province.in-DIR-DAT |
| FUT | 24 | кӀанда = кӀан-да = want-FUT |
| PST | 22 | Анай = ана-й = there-PST |
| INF | 22 | къачуз = къачун-з = take-INF |
| INESS-SPSS | 20 | кьилел = кьил-е-л = chapter-INESS-SPSS |
| Q | 19 | пачагьни = пачагь-ни = king-Q |
| AOP | 19 | авай = ава-ай = is-AOP |
| SPSS | 18 | балкӀандал = балкӀан-л = horse-SPSS |
| NEG | 18 | амач = ама-ч = be.in.CONT-NEG |
| DIR-GEN | 17 | булахдин = булах-ди-н = spring-DIR-GEN |
| COND | 14 | ятӀа = я-тӀа = cop-COND |
| PL-FOC | 13 | тупӀаларни = тупӀал-ар-ни = ring-PL-FOC |
| INELAT | 13 | гьанай = гьан-ай = that-INELAT |
| PTP | 12 | авай = ава-й = is-PTP |
| DIR | 12 | ашукьди = ашукь-ди = ashuq-DIR |
| POESS | 11 | захъ = за-хъ = 1sg.ERG-POESS |
| HORT | 10 | ийин = ийи-н = make-HORT |
| OBL-SPSS | 9 | балкӀандал = балкӀан-ди-л = horse-OBL-SPSS |
| GEN | 9 | Адан = ада-н = he-GEN |
| AOP-TEMP | 8 | хьайила = хьа-ай-ла = happened-AOP-TEMP |
| AND | 7 | зунни = зун-ни = 1sg.abs-AND |
| MSD | 7 | фин = фе-н = go-MSD |
| ERG-DAT-FOC | 7 | жувазни = жув-ди-з-ни = us-ERG-DAT-FOC |
| IMC | 7 | лугьуз = лугьун-з = say-IMC |
| ENT-AOP | 7 | туькӀуьрдай = туькӀуьрайла-да-ай = creating.after-ENT-AOP |
| PROH | 7 | тамир = та-мир = leave-PROH |
| PST-TEMP | 7 | хтайла = хтун-й-ла = return-PST-TEMP |
| PERF-PTP | 7 | хьанвай = хьун-нва-й = be-PERF-PTP |
| IMPF-PST | 6 | жезвай = жен-зва-й = being-IMPF-PST |
| ERG-FOC | 6 | балкӀандини = балкӀан-ди-ни = horse-ERG-FOC |
| OBL-POESS | 6 | дидедихъ = диде-ди-хъ = mother-OBL-POESS |
| ABS.PL | 6 | ибур = и-бур = this-ABS.PL |
| AOP-SBST | 6 | авайди = ава-ай-ди = is-AOP-SBST |
| PL-AOR | 6 | динжарна = динжвалда-ар-на = will.have.a.rest-PL-AOR |
| IMPF-NEG | 6 | жезвач = же-зва-ч = be-IMPF-NEG |
| AD | 6 | патав = пата-в = side.on-AD |
| PL-ERG | 5 | юлдашари = юлдаш-ар-ди = friend-PL-ERG |
| PL-ERG-DAT | 5 | немецариз = немец-ар-ди-з = german-PL-ERG-DAT |
| DAT-FOC | 5 | Зазни = за-з-ни = 1sg.ERG-DAT-FOC |
| DIR-FOC | 5 | дежурнидини = дежурни-ди-ни = on.duty-DIR-FOC |
| FUT-PST | 5 | лугьудай = лугьу-да-й = say-FUT-PST |
| PERF-NEG | 5 | хьанвач = хьа-нва-ч = happen-PERF-NEG |
| ERG-POESS | 5 | мехъерихъ = мехъерар-ди-хъ = wedding-ERG-POESS |
| DIR-GEN-ERG | 5 | Гададини = гада-ди-н-ди = boy-DIR-GEN-ERG |
| AOR-NEG | 5 | хьанач = хьун-на-ч = be-AOR-NEG |
| ERG-SBSS-EL | 4 | мугьубатдикай = мугьубат-ди-к-ай = love-ERG-SBSS-EL |
| IMPF-PTP-SBST | 4 | тазвайди = тан-зва-й-ди = leave-IMPF-PTP-SBST |
| OBL-SUB-EL | 4 | цӀайиникай = цӀайин-ди-к-ай = fire's-OBL-SUB-EL |
| PERF-PST | 4 | хьанвай = хьун-нва-й = be-PERF-PST |
| OBL-AD-EL | 4 | вичивай = вич-ди-в-ай = himself-OBL-AD-EL |
| IMPF-PTP | 4 | кӀанзавай = кӀан-зва-й = want-IMPF-PTP |
| AOC-NEG | 4 | ганач = гун-на-ч = give-AOC-NEG |
| ABS | 4 | им = и-м = this-ABS |

### 6.3 Frequent word forms and their most common analysis

Form = segmentation = gloss (times this analysis was used / times the form occurs). Use these as given.

- лагьана = лагьа-на = say-AOR (76/145)
- са = са = one (109/110)
- и = и = this (90/91)
- хьана = хьа-на = happened-AOR (19/58)
- лугьуда = лугьу-да = say-ENT (48/58)
- за = за = 1sg.ERG (58/58)
- зун = зун = 1sg.abs (51/51)
- я = я = was (28/42)
- чун = чун = 1pl.abs (39/39)
- фена = фе-на = go-AOR (14/37)
- заз = за-з = 1sg.ERG-DAT (31/32)
- ки = ки = that (29/29)
- им = им = he (18/27)
- ваз = ва-з = 2sg-DAT (19/25)
- руш = руш = girl (25/25)
- хьи = хьи = that (23/24)
- а = а = that (21/23)
- чи = чи = 1pl.gen (22/22)
- гьа = гьа = that,.the.same (19/22)
- ма = ма = you.know (19/21)
- бес = бес = but (17/20)
- сонра = сонра = after (19/19)
- галаз = галаз = with (14/19)
- кицӀ = кицӀ = dog (15/18)
- чна = чна = 1pl.erg (18/18)
- ахпа = ахпа = then (14/17)
- зунни = зун-ни = 1sg.abs-FOC (13/15)
- авай = ава-й = is-PTP (6/15)
- атана = атай-на = coming-AOR (6/15)
- тир = тир = was (15/15)
- вичин = вич-ди-н = himself-OBL-GEN (6/15)
- ава = ава = cop (13/15)
- вун = вун = 2sg.abs (15/15)
- сад = сад = one (15/15)
- зу = зу = my (13/14)
- ам = ам = it (13/14)
- вуч = вуч = what (14/14)
- хтана = хтун-на = return-AOR (5/13)
- зи = зи = 1sg.gen (13/13)
- ибур = ибур = these (9/13)
- пара = пара = very (12/13)
- ви = ви = 2sg.gen (12/12)
- мад = мад = more (12/12)
- лугьузва = лугьун-зва = say-IMPF (10/12)
- хьуй = Хьуй = Let.it.be (3/11)
- кьве = кьве = two (11/11)
- гила = гила = now (10/11)
- гана = га-на = give-AOR (6/11)
- хъсан = хъсан = good (11/11)
- гада = гада = boy (11/11)
- вуна = вун-ди = 2sg.abs-ERG (7/11)
- чаз = чи-з = 1pl.gen-DAT (10/11)
- гаф = гаф = word (10/10)
- чан = чан = dear (6/10)
- хьанва = хьа-нва = happened-PERF (8/10)
- жеда = же-да = be-ENT (5/10)
- ида = ида = her (8/10)
- фида = фе-е = go-INESS (4/10)
- гьуьлуьн = гьуьлун-ди-н = sea-OBL-GEN (10/10)
- туш = туш = cop.NEG (5/9)
- пачагь = пачагь = king (9/9)
- мадни = мад-ни = more-FOC (7/9)
- гьакӀ = ГьакӀ = like.that (5/9)
- фу = фу = bread (8/8)
- гьикӀ = гьикӀ = how (8/8)
- иер = иер = beautiful (8/8)
- физва = фин-зва = go-IMPF (6/8)
- амач = ама-ч = be.in.CONT-NEG (5/8)
- хъфена = хъфин-на = go-AOR (3/7)
- вири = вири = all (7/7)
- ана = ана = there (7/7)
- кьилел = кьил-е-л = chapter-INESS-SPSS (4/7)
- къачуна = къачу-на = take-AOR (6/7)
- гьар = гьар = every (7/7)
- вич = вич = himself (6/7)
- маса = маса = other (7/7)
- кӀанда = кӀан-да = want-FUT (4/7)
- береда = бере-е = time-INESS (6/7)
- лугьуз = лугьу-з = say-DAT (4/7)
- ваъ = ваъ = no (7/7)
- ва = ва = and (7/7)
- ибуру = ибур-ди = these-ERG (6/7)
- ина = ина = here (7/7)
- авуна = авун-на = make,.do-AOC (4/7)
- кӀанзава = кӀан-зва = want-IMPF (7/7)
- зани = за-ни = 1sg.ERG-FOC (7/7)
- пуд = пуд = three (7/7)
- мама = мама = mother (4/7)
- акъатна = акъат-на = apperance-AOR (5/7)
- гадади = гада-ди = boy-ERG (7/7)
- акуртӀа = акур-тӀа = seen-COND (3/7)
- муаллим = муаллим = teacher (6/6)
- ийин = ийи-н = make-HORT (4/6)
- абур = абур = they (5/6)
- анай = ана-й = there-PST (4/6)
- ша = ша = come (5/6)
- ну = ну = well (6/6)
- жи = жи = our (5/6)
- седакъет = Седакъет = Sedaget (6/6)
- элкъвена = элкъвез-на = turns-AOR (3/6)
- аваз = ава-з = is-DAT (5/6)
- эхир = эхир = after.all (6/6)
- гададини = гада-ди-н-ди = boy-DIR-GEN-ERG (5/6)
- винел = винел = on (6/6)
- кьван = кьван = so.much (6/6)
- идаз = идани-з = he.also-DAT (3/6)
- гьадаз = гьада-з = she-DAT (5/6)
- яр = яр = sweetheart (6/6)
- гьана = гьана = there (5/6)
- гьатна = гьатун-на = enter-AOC (2/5)
- стха = стха = brother (5/5)
- алай = ала-й = is.there-PST (2/5)
- патав = патав = to (3/5)
- кьил = кьил = head (4/5)
- туна = ту-на = keep-AOR (2/5)
- гуда = гуда-да = give-ENT (2/5)
- це = це = order.IMPV (5/5)
- ашукьди = ашукь-ди = ashuq-DIR (4/5)
- самур = Самур = "Samur" (4/5)
- цай = цай = fire (5/5)
- ибуруни = ибуруни = They.and (2/5)
- къвезва = къве-зва = come-IMPF (4/5)
- идани = ида-ни = her-FOC (1/5)
- адаз = ада-з = he-DAT (3/5)
- балкӀандал = балкӀан-л = horse-SPSS (3/5)
- ван = ван = voice (5/5)
- тухуда = туху-да = take-ENT (4/5)
- има = има = this.one (4/5)
- кӀвале = кӀвал-е = house-INESS (4/5)
- жаза = жаза = punishment (5/5)
- захъ = за-хъ = 1sg.ERG-POESS (5/5)
- эверна = эверин-на = call-AOR (2/5)
- яхцӀур = яхцӀур = fourty (4/5)
- диде = диде = mother (5/5)
- рехъ = рехъ = road (4/5)
- вилик = вилик = before (5/5)
- аватна = аватун-на = fall-AOR (3/5)
- гъана = гъана-на = bring-AOR (3/5)
- безханум = Безханум = Bezkhanum (5/5)
- инал = ина-л = here-SPSS (3/5)
- бубади = буба-ди = father-ERG (2/5)
- гевгьерар = гевгьерар-ар = pearls-PL (5/5)
- яни = я-ни = cop-Q (2/5)
- палкан = палкан = horse (5/5)
- ашукь = ашукь = ashuq (5/5)
- хвена = хвена-на = kept-AOR (4/5)
- ча = ча = give (4/5)
- ун = ун = yes (5/5)
- муаллимди = муаллим-ди = teacher-ERG (5/5)
- дидедин = диде-ди-н = mother-DIR-GEN (3/5)
- кӀвала = кӀвал-е = house-INESS (4/4)
- акуна = акун-на = see-AOR (2/4)
- исятда = исятда-е = now-INESS (4/4)
- на = на = you (2/4)
- яд = яд = water (4/4)
- икьрар = икьрар-ар = decision-PL (2/4)
- цӀийи = цӀийи = new (4/4)
- вилаятдиз = вилаятда-ди-з = province.in-DIR-DAT (3/4)
- эскервиле = эскервил-е = military.service-INESS (3/4)
- авач = ава-ч = is-NEG (4/4)
- вегьена = вегьен-на = threw-AOC (3/4)
- къведа = къве-да = come-ENT (2/4)
- гуз = гуда-з = give.will-DAT (1/4)
- югъ = югъ = day (4/4)
- накьв = накьв = soil (4/4)
- лугьудай = лугьу-да-й = say-FUT-PST (3/4)
- белке = белке = maybe (4/4)
- чир = чир = knowledge (4/4)
- чӀавуз = чӀавуз = time.in (2/4)
- адан = ада-н = he-GEN (3/4)
- кӀвализ = кӀвал-ди-з = house-OBL-DAT (4/4)
- балкӀанди = балкӀан-ди = horse-ERG (4/4)
- хер = хер = wound (4/4)
- арадлай = арадлай = a.while.after (4/4)
- фин = фе-н = go-MSD (2/4)
- авайди = ава-ай-ди = is-AOP-SBST (2/4)
- еке = еке = great (4/4)
- ибурни = ибур-ни = these-FOC (1/4)
- гъиляй = гъиляй = arm.from (3/4)
- ятӀа = я-тӀа = cop-COND (3/4)
- къеле = къеле = fortress (4/4)
- къачуда = къачун-да = take-FUT (2/4)
- вичи = вич-ди = himself-ERG (4/4)
- буба = буба = father (4/4)
- жува = жув-ди = us-ERG (4/4)
- шагьдагъдин = Шагьдагъ-ди-н = Shahdag-OBL-GEN (4/4)
- хьиз = хьиз = as (2/4)
- гадани = гада-ни = boy-FOC (2/4)
- рази = рази = agree (4/4)
- чал = ча-л = water-SPSS (2/4)
- ганач = гун-на-ч = give-AOC-NEG (4/4)
- ашукьдиз = ашукь-ди-з = ashuq-ERG-DAT (3/4)
- вуш = вуш = what (4/4)
- чӀехи = чӀехи = great (2/4)
- хьанвай = хьун-нва-й = be-PERF-PST (2/4)
- гваз = гваз = with (3/4)
- ханума = ханум-ди = Ma'am-ERG (4/4)
- икьван = икьван = so.much (3/4)
- руша = руш-ди = girl-ERG (3/4)
- къван = къван = stone (4/4)
- кьиса = кьиса = a.story (4/4)
- ама = ама = still.be,.remain (3/4)
- жаваб = жаваб = answer (4/4)
- къачуз = къачун-з = take-INF (4/4)
- мугьубатдин = мугьубат-ди-н = love-ERG-GEN (2/3)
- йифиз = йиф-ди-з = night-OBL-DAT (2/3)
- шикил = шикил = picture (3/3)
- руказ = руказ-ди-з = forest.to-OBL-DAT (3/3)
- къулухъ = къулухъ = after (3/3)
- вилер = вил-ер = eye-PL (3/3)
- лагь = лагьа = say.IMP (2/3)
- тӀварчиз = тӀвар-ди-з = name-ERG-DAT (3/3)
- дастан = дастан = dastan (3/3)
- икӀ = икӀ = like.this (2/3)
- къула = къул-е = fireplace-INESS (2/3)
- хуьруьз = хуьр-ди-з = village-OBL-DAT (2/3)
- хва = хва = son (3/3)
- квез = квез = 2pl.dat (2/3)
- эвецӀна = эвецӀна-на = went.down-AOR (1/3)
- кани = кани-ди = dear-ERG (2/3)
- аялар = аял-ар = child-PL (3/3)
- рушан = руш-ди-н = girl-ERG-GEN (3/3)
- гафар = гаф-ар = word-PL (2/3)
- агъуз = агъуз = down (3/3)
- иси = Иси = Isi (3/3)
- кутада = кутада-да = put.ENT-ENT (3/3)
- ихьтин = ихьтин = such (3/3)
- шумуд = шумуд = more (3/3)
- гагьатзава = гагьатун-зва = escape-IMPF (2/3)
- анжах = анжах = only (3/3)
- чара = чара = means (2/3)
- гузва = гун-зва = to.give-IMPF (1/3)
- хьир = хьир = even (3/3)
- ахъайда = ахъа-й-да = open-PST-ENT (2/3)
- акъудна = акъудин-на = let.us.out-AOR (1/3)
- хьайила = хьа-ай-ла = happened-AOP-TEMP (2/3)
- къерардиз = къерар-ди-з = decision-OBL-DAT (2/3)
- ха = ха = ha (3/3)
- эвел = эвел = before (3/3)
- миграгъ = Миграгъ = Migragh (2/3)
- юлдаш = юлдаш = friend (3/3)
- галай = галай = was (2/3)
- зазни = за-з-ни = 1sg.ERG-DAT-FOC (3/3)
- кхьана = кхьин-на = write-AOR (3/3)
- вучин = вуч-ди-н = what-ERG-GEN (3/3)
- гьиниз = гьиниз = where (2/3)
- тухвана = тухвана-на = bringing.AOC-AOR (2/3)
- кьуна = кьуна-на = took-AOR (2/3)
- чкадал = чка-е-л = place-INESS-SPSS (2/3)
- кӀанзавай = кӀан-зва-й = want-IMPF-PTP (2/3)
- ибурун = ибур-ди-н = these-ERG-GEN (2/3)
- хьайитӀа = хьайитӀа = be.AOP.COND (2/3)
- 04 = 04 = 04 (3/3)
- паталай = патал-ай = side.on-INELAT (1/3)
- гумир = гумир = export (3/3)
- къеледиз = къеле-ди-з = fortress-OBL-DAT (3/3)
- шив = шив = steed (3/3)
- ада = ада = he (2/3)
- къе = къе = today (3/3)
- инсан = инсан = man (3/3)
- хвеши = хвеши = happy (3/3)
- гьич = гьич = never (3/3)
- стхани = стха-ни = brother-FOC (2/3)
- сакӀани = сакӀани = in.no.way (2/3)
- хьанач = хьун-на-ч = be-AOR-NEG (2/3)
- хуьруьн = хуьр-ди-н = village-ERG-GEN (2/3)
- къене = къен-е = inside-INESS (2/3)
- кьуьзуь = кьуьзуь = old (3/3)
- къари = къари = old.woman (3/3)
- вутӀ = вутӀ = where (3/3)
- гъел = гъел = plough (3/3)
- вах = вах = sister (3/3)
- къачу = къачу = take.IMPV (2/3)
- хтанва = хта-нва = return-PERF (3/3)
- къуна = къуна = took (1/3)
- севда = Севда = Sevda (3/3)
- вил = вил = eye (3/3)
- ахвара = ахвар-е = dream-INESS (2/3)
- вак = вак = pig (2/3)
- дидедиз = диде-ди-з = mother-DIR-DAT (2/3)
- эрзе = эрзе = statement (3/3)
- арада = арада-е = between-INESS (2/3)
- чизва = чи-зва = know-IMPF (2/3)
- рушни = руш-ни = girl-FOC (2/3)
- ибурин = ибур-ди-н = these-ERG-GEN (1/3)
- хьурай = хьурай-ай = be.will-AOP (2/3)
- хкведа = хкве-да = return-ENT (3/3)
- рушаз = руш-ди-з = girl-ERG-DAT (2/3)
- акъадарда = акъадарда = mount.ENT (3/3)
- бацӀ = БацӀ = Bats (3/3)

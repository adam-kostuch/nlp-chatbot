# Raport – Transformery: Encoder-only, Decoder-only, Encoder–Decoder

Kod i wszystkie wyniki: `transformery.ipynb`. Dane testowe: `data/lab5.json`. Tabele: `results/lab5/`. Wszystko działa lokalnie na CPU (Apple, 48 GB RAM) w PyTorch i Hugging Face Transformers 5, bez płatnych API. Metryki (EM, F1, ROUGE-L, distinct-2) są zaimplementowane w notatniku.

## 1. Modele

| Model | Rodzina | Parametry | Warstwy | Głowy | Tokenizer | Kontekst | Pozycje | Trening | Zastosowania |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HerBERT base | Encoder-only | 124M | 12 | 12 | BPE, 50k | 514 | absolutne, uczone | MLM + SSO, polskie korpusy | MLM, klasyfikacja, NER |
| HerBERT sentiment | Encoder-only | 124M | 12 | 12 | BPE, 50k | 514 | absolutne, uczone | HerBERT dostrojony do sentymentu | klasyfikacja |
| XLM-R base SQuAD2 | Encoder-only | 277M | 12 | 12 | Unigram, 250k | 514 | absolutne, uczone | MLM na 100 językach + SQuAD 2.0 | ekstrakcyjne QA |
| Qwen2.5-0.5B-Instruct | Decoder-only | 494M | 24 | 14 | byte-level BPE, 152k | 32768 | RoPE | następny token + instrukcje | czat, generowanie |
| Qwen2.5-1.5B-Instruct | Decoder-only | 1544M | 28 | 12 | byte-level BPE, 152k | 32768 | RoPE | następny token + instrukcje | czat, generowanie |
| mT0 base | Encoder–Decoder | 582M | 12 + 12 | 12 | Unigram, 250k | bez limitu (trening 1024) | względne (relative bias) | span corruption + prompty xP3 | QA, zadania z promptem |
| opus-mt-tc-en-pl | Encoder–Decoder | 78M | 6 + 6 | 8 | SentencePiece, 65k | 512 | sinusoidalne | tłumaczenie (OPUS) | tłumaczenie EN→PL |
| DistilBART CNN | Encoder–Decoder | 306M | 12 + 6 | 16 | BPE, 50k | 1024 | absolutne, uczone | odszumianie + CNN/DailyMail | streszczanie EN |

Główne modele rodzin to HerBERT, Qwen2.5 i mT0. Pozostałe są gotowymi checkpointami dostrojonymi do konkretnego zadania.

## 2. Tokenizacja (22 teksty, 11 par PL–EN)

Teksty zawierają terminy medyczne, liczby, ceny, e-mail, kod Pythona i polskie znaki.

| Tokeny na słowo | HerBERT | XLM-R | Qwen2.5 | mT0 | Marian | BART |
| --- | --- | --- | --- | --- | --- | --- |
| angielski | 2.99 | 2.07 | 1.95 | 1.87 | 1.86 | 1.87 |
| polski | **2.26** | 2.46 | 3.17 | 2.49 | 3.31 | 3.96 |

- Tokeny specjalne: HerBERT, XLM-R i BART `<s>`, `</s>`, `<pad>`, `<unk>`, `<mask>`. Qwen nie ma `<unk>` i ma tokeny czatu (`<|im_start|>`, `<|im_end|>`). mT0 i Marian używają tylko `</s>`, `<pad>`, `<unk>`.
- Żaden tokenizer nie dał `<unk>`. Qwen działa na bajtach, więc „ę” zapisuje jako „ÄĻ”.
- Przykład: „bisoprololu” to `bi so pro lo lu` w HerBERT, a `bis op rol olu` w XLM-R. Cena „1 299,99 zł” to 38 tokenów w Qwen i 23 w mT0.
- Wniosek: modele z angielskim słownikiem tną polskie słowa 1,5–2 razy drobniej. Przez to polski tekst zużywa więcej kontekstu i jest wolniej generowany.

## 3. Zadania charakterystyczne

| Rodzina | Zadanie | Przykłady | Wynik |
| --- | --- | --- | --- |
| Encoder-only | MLM (HerBERT) | 17 | top-1 0.647, top-5 0.882 |
| Encoder-only | sentyment (HerBERT) | 18 | accuracy 0.833 |
| Decoder-only | kontynuacja (Qwen 0.5B) | 15 | 24 słowa, distinct-2 0.997, bez powtórzeń |
| Decoder-only | pytania otwarte | 15 | trafne: Qwen 0.5B 0.267, Qwen 1.5B 0.600 |
| Encoder–Decoder | tłumaczenie EN→PL (Marian) | 15 | F1 0.852, ROUGE-L 0.835 |
| Encoder–Decoder | streszczanie EN (DistilBART) | 15 | F1 0.396, ROUGE-L 0.326, kompresja 0.70 |

- MLM: „Mikołaj Kopernik urodził się w [MASK]” daje „Krakowie” zamiast „Toruniu”. Gramatyka jest zawsze dobra, fakty nie.
- Sentyment: wszystkie 3 błędy to zdania neutralne („Sklep jest otwarty od 9 do 17.”) uznane za pozytywne z pewnością ponad 0.9.
- Qwen 0.5B: „Stolica Francji jest Stowarzyszenie Wielkiej Brytanii”. Qwen 1.5B: „Polska wstąpiła do UE w 1995 roku”, „Pana Tadeusza napisał Józef Ignacy Gąsiorowski”.
- Marian: prawie wszystkie tłumaczenia są poprawne, różnice to synonimy („następny” zamiast „przyszły”).
- DistilBART wycina całe zdania z artykułu zamiast pisać streszczenie własnymi słowami.

## 4. QA z kontekstem (32 pytania)

| Model | Rodzina | Exact Match | F1 | ms / pytanie |
| --- | --- | --- | --- | --- |
| **XLM-R SQuAD2** | Encoder-only | **1.000** | **1.000** | **18** |
| Qwen2.5-0.5B | Decoder-only | 0.469 | 0.727 | 282 |
| Qwen2.5-1.5B | Decoder-only | 0.500 | 0.805 | 632 |
| mT0 base | Encoder–Decoder | 0.875 | 0.962 | 79 |

Encoder wskazuje fragment kontekstu, więc nie może zmyślić ani zmienić formy słowa. Decodery znają odpowiedź, ale piszą pełne zdanie („W 1991 roku wydano pierwszą wersję Pythona.”, „1047 km”), co obniża EM. mT0 czasem zmienia formę („Bałtyckie” zamiast „Morza Bałtyckiego”). EM jest liczone po zamianie na małe litery i usunięciu interpunkcji. Lista poprawnych odpowiedzi zawiera też odmienione formy.

## 5. Attention (HerBERT)

Trzy pary zdań: „zamek” (budowla / zamek w drzwiach), „bez” (krzew / przyimek) i zaimki „go” / „ją” w zdaniach „Anna kupiła książkę i album. Otworzyła go.” oraz „Anna kupiła album i książkę. Otworzyła ją.”. Mapy obejmują głowy 1, 6 i 11 w warstwie 10 oraz porównanie warstw 3 i 10.

![Para 1](report/attention_para1.png)
![Para 3](report/attention_para3.png)
![Warstwy](report/attention_warstwy.png)

- Średnio najwięcej uwagi idzie na poprzedni kawałek tego samego słowa („dziliśmy” 0.77), kropkę i `</s>`. Oba znaczenia „zamka” wyglądają podobnie.
- „bez” jako przyimek patrzy na „kurtki” (0.11). „bez” jako krzew patrzy głównie na „zakwitł”.
- Pojedyncze głowy są bardziej czytelne. Głowa 10 w warstwie 7 łączy „go” z „album” (0.87, a z „książkę” tylko 0.09). Ta sama głowa w warstwie 10 łączy „ją” z „książkę” (0.66). We wczesnych warstwach takiego powiązania nie ma.
- Zastrzeżenie: wagi attention pokazują, skąd model bierze informację, ale nie są pełnym wyjaśnieniem decyzji. Dalsze przetwarzanie robią też warstwy FFN i połączenia rezydualne.

## 6. Parametry generowania (Qwen2.5-0.5B)

Ustawienia bazowe: sampling, temperature 0.7, top-k 50, top-p 0.9, 100 nowych tokenów, repetition penalty 1.0. W każdym teście zmieniamy jeden parametr. Testy obejmują 3 prompty i 3 ziarna. Różnorodność to średnia odległość Jaccarda między odpowiedziami dla różnych ziaren.

| Parametr | Wartość | Różnorodność | Słowa | distinct-2 | Powtórzone 3-gramy | Obce znaki |
| --- | --- | --- | --- | --- | --- | --- |
| greedy | – | 0.000 | 35 | 0.813 | 0.150 | 0.000 |
| temperature | 0.2 | 0.808 | 37 | 0.811 | 0.153 | 0.003 |
| temperature | 0.7 | 0.866 | 36 | 0.997 | 0.000 | 0.002 |
| temperature | 1.2 | 0.912 | 34 | 0.992 | 0.000 | 0.004 |
| top-k | 10 / 30 / 50 | 0.872 / 0.860 / 0.866 | 36 / 40 / 36 | 0.976 / 0.988 / 0.997 | 0.007 / 0.002 / 0.000 | ~0 |
| top-p | 0.5 / 0.9 / 1.0 | 0.792 / 0.866 / 0.884 | 38 / 36 / 36 | 0.905 / 0.997 / 0.984 | 0.058 / 0.000 / 0.005 | ~0 |
| max new tokens | 50 / 100 / 200 | 0.875 / 0.866 / 0.861 | 21 / 36 / 65 | 1.000 / 0.997 / 0.950 | 0.000 / 0.000 / 0.019 | ~0 |
| repetition penalty | 1.0 / 1.2 / 1.5 | 0.866 / 0.877 / 0.920 | 36 / 39 / 38 | 0.997 / 1.000 / 1.000 | 0.000 | ~0 |

- Greedy i temperatura 0.2 wpadają w pętle: „Wysokie wody, wysokie wersy, wysokie wody…”.
- Temperatura 1.2 daje bełkot z cyrylicą: „Krakow to велиki kracja rozwojowej…”.
- Mniejsze top-p i top-k zmniejszają różnorodność. Repetition penalty usuwa powtórzenia, przy 1.5 tekst jest najbardziej zróżnicowany.
- Max new tokens zmienia tylko długość, a w dłuższych tekstach pojawiają się powtórzenia.
- Poprawność faktów i języka jest słaba przy każdym ustawieniu („Kraków to stolica Polski w północnej części Polski”). Parametry tego nie naprawią, to ograniczenie modelu 0.5B.

## 7. Wydajność

Wszystkie modele działały na tym samym CPU, z jednym uruchomieniem rozgrzewkowym. Średnie są z 5 wejść. Modele generatywne tworzyły do 50 nowych tokenów metodą greedy. TTFT to czas do pierwszego wygenerowanego tokenu, mierzony w `LogitsProcessor`.

| Model | Ładowanie [s] | RAM wag [MB] | Dysk [MB] | Czas [ms] | TTFT [ms] | Tokeny | Tokeny/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HerBERT | 0.9 | 475 | 624 | 15.6 | – | – | – |
| HerBERT sentiment | 0.1 | 475 | 475 | 13.8 | – | – | – |
| XLM-R QA | 0.3 | 1058 | 1058 | 17.1 | – | – | – |
| Qwen2.5-0.5B | 0.6 | 1885 | 942 | 757 | 55 | 41 | 54 |
| Qwen2.5-1.5B | 1.1 | 5889 | 2944 | 1473 | 132 | 33 | 21.5 |
| mT0 base | 0.8 | 2222 | 2222 | 67 | 38 | 4 | 51 |
| Marian | 0.5 | 425 | 211 | 35 | 8.5 | 9 | 260 |
| DistilBART | 1.3 | 1166 | 1166 | 269 | 35 | 41 | 151 |

Qwen zajmuje w RAM dwa razy więcej niż na dysku, bo wagi bfloat16 są wczytywane jako float32. Cały proces z 8 modelami zajmuje około 13 GB.

KV-cache (Qwen2.5-0.5B, dokładnie 50 nowych tokenów):

| Kontekst | Z cache [tokeny/s] | Bez cache [tokeny/s] | Przyspieszenie |
| --- | --- | --- | --- |
| 64 | 53.0 | 14.4 | 3.7× |
| 256 | 47.1 | 7.8 | 6.0× |
| 1024 | 37.8 | 2.9 | 13× |

TTFT nie zależy od cache, bo pierwszy krok i tak liczy cały prompt. Bez cache każdy kolejny token wymaga ponownego przeliczenia całego tekstu, więc różnica rośnie z długością kontekstu.

## 8. Wnioski

1. **Encoder-only** jest najlepszy do rozumienia tekstu i odpowiedzi „z tekstu”: jest najszybszy (około 15 ms), najmniejszy i nie zmyśla. Nie umie jednak generować.
2. **Decoder-only** jest najbardziej uniwersalny (czat, kontynuacja, QA), ale małe modele po polsku często zmyślają, a polski tekst kosztuje je dużo tokenów. Trzy razy większy model jest wyraźnie lepszy, ale też trzy razy wolniejszy.
3. **Encoder–Decoder** najlepiej przekształca tekst (tłumaczenie, streszczenie, krótkie odpowiedzi). mT0 w QA prawie dorównuje encoderowi i jest szybszy od decoderów.
4. Jakość generowania zależy od parametrów: najlepiej wypada umiarkowana temperatura (0.7) z repetition penalty 1.2. Greedy i niska temperatura dają pętle, a wysoka temperatura bełkot.
5. KV-cache jest konieczny przy dłuższym kontekście (13 razy szybciej przy 1024 tokenach).

**Ograniczenia:** zbiory testowe są małe (15–32 przykładów) i przygotowane ręcznie, a pomiary czasu dotyczą jednego komputera. Zamiast polskiego Bielika użyto Qwen2.5-1.5B, bo Bielik wymaga logowania i akceptacji licencji na Hugging Face.

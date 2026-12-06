# Raport – ekstrakcja informacji z polskich tekstów

Kod: `extract.py`, eksperymenty: `ekstrakcja_informacji.ipynb`. Bez generatywnych modeli językowych.

## Dane

100 tekstów (51–620 znaków), z czego 60 oznaczonych ręcznie: 20 walidacyjnych (strojenie) i 40 testowych. Typy encji: PER, ORG, LOC, DATE, MONEY, PERCENT. Dane zawierają też 17 relacji, 22 zdarzenia i 15 wzmianek NIL, a także nazwy wieloznaczne (Cracovia, Omega, Jaguar, Wisła).

## Metody

- **NER:** reguły (regex i słowniki z obcinaniem końcówek), spaCy `pl_core_news_sm` i Stanza. Etykiety są ujednolicone, a kwoty i procenty zawsze pochodzą z reguł.
- **Normalizacja:** daty do ISO, kwoty do liczby z walutą, procenty do liczby.
- **NEL/NED:** kandydaci z `wbsearchentities`, szczegóły z `wbgetentities`. Strategia *first* bierze pierwszy wynik, a *context* sprawdza typ, dziedzinę i słowa z kontekstu, z możliwością zwrócenia NIL. Kod obsługuje błędy HTTP, limity zapytań i cache.
- **Relacje i zdarzenia:** wzorce między encjami w jednym zdaniu oraz wyzwalacze z argumentami. Brak argumentu daje `null`.

## NER (test)

| Metoda | Typy | P | R | F1 | ms / tekst | Pamięć |
| --- | --- | --- | --- | --- | --- | --- |
| reguły | PER/ORG/LOC | 0.926 | 0.808 | 0.863 | 0.1 | ~0 MB |
| spaCy | PER/ORG/LOC | 0.766 | 0.756 | 0.761 | 2.8 | ~340 MB |
| **Stanza** | PER/ORG/LOC | 0.914 | 0.949 | **0.931** | 27.9 | ~550 MB |
| **reguły** | DATE/MONEY/PERCENT | 1.000 | 1.000 | **1.000** | 0.1 | |
| spaCy | DATE/MONEY/PERCENT | 0.615 | 0.308 | 0.410 | 2.8 | |
| Stanza | DATE/MONEY/PERCENT | 0.818 | 0.346 | 0.486 | 27.9 | |

Recall w trudnych grupach:

| Grupa | reguły | spaCy | Stanza |
| --- | --- | --- | --- |
| wielowyrazowe (29) | 0.724 | 0.759 | 0.931 |
| odmienione (41) | 0.756 | 0.902 | 0.951 |
| spoza słownika (22) | 0.364 | 0.636 | 0.909 |

## NEL/NED (test, 78 wzmianek, w tym 12 NIL)

| Miara | first | context |
| --- | --- | --- |
| Accuracy | 0.679 | **0.846** |
| NIL precision / recall | 0.500 / 0.083 | 0.579 / 0.917 |

Recall@1/3/5/10 kandydatów: 0.788 / 0.924 / 0.955 / 0.955. Przy encjach z NER accuracy linkowania wynosi 0.795 dla Stanzy, 0.692 dla reguł i 0.654 dla spaCy.

## Relacje i zdarzenia (test)

| Encje | rel F1 | event F1 | organizacja | miejsce | data | kwota |
| --- | --- | --- | --- | --- | --- | --- |
| złote | 0.909 | 0.966 | 0.929 | 0.929 | 1.0 | 1.0 |
| reguły | 0.800 | 0.966 | 0.857 | 0.714 | 1.0 | 1.0 |
| spaCy | 0.588 | 0.966 | 0.357 | 0.857 | 1.0 | 1.0 |
| Stanza | 0.857 | 0.966 | 0.929 | 0.929 | 1.0 | 1.0 |

## Czas i zasoby

Cały proces z cache Wikidata zajmuje 4 ms na tekst z regułami, 6 ms ze spaCy i 36 ms ze Stanzą. Bez cache dominuje Wikidata (około 0.5 s na tekst).

## Przykłady

- Poprawny: *„15 maja 2026 roku firma Comarch zainwestowała 2 miliony złotych w nowe biuro w Krakowie.”* daje `INVESTMENT`, Comarch, 2000000 PLN, Kraków, 2026-05-15.
- Poprawny: „Cracovii” w tekście o hokeju daje klub hokejowy (strategia first daje Kraków).
- Poprawny: „Restauracja Jaguar” daje NIL.
- Błąd: Amazon, Microsoft i Meksyk dostają NIL, bo nazwy są wieloznaczne, a kontekst ich nie rozstrzyga.
- Błąd: „Wisły” (miasto) zostało połączone z rzeką.
- Błąd: lematyzator zwraca „Płocko” i „Uniwersytet Jagiellońskiego”, przez co linkowanie zawodzi.
- Błąd: organizacja w poprzednim zdaniu daje `organization = null`.
- Błąd NER: spaCy oznacza „Amazon”, „Tesla” i „Asseco Poland” jako PER, „Agrobudzie” jako LOC, a przymiotniki „izraelską” i „serbskiego” jako LOC.
- Błąd NER: spaCy dokleja do nazw sąsiednie słowa („Spółka Polpharma”, „Zarząd Budimeksu”), a reguły nie znają nazw spoza słownika („Perrigo”, „Bukareszcie”).
- Błąd relacji: w *„Omega Pharma, belgijski producent leków bez recepty, została przejęta przez Perrigo”* encje są za daleko od siebie (limit 45 znaków), więc nie ma relacji `przejęła`.
- Błąd relacji: w *„Studio CD Projekt Red z siedzibą w Warszawie…”* spaCy dzieli zdanie po „CD”, więc nie ma relacji `siedziba_w`.
- Błąd relacji przez NER: spaCy nie znajduje „DataLeaf” ani „Formula Systems”, więc znikają relacje `pracuje_w` i `przejęła`.

## Odpowiedzi na pytania

1. **Najlepszy NER:** dla nazw Stanza, dla dat, kwot i procentów reguły.
2. **Reguły vs ML:** reguły są precyzyjne i szybkie, ale słabe poza słownikiem (36%), a ich wynik jest zawyżony przez słownik. ML lepiej uogólnia.
3. **Wielowyrazowe, odmienione i spoza słownika:** najlepiej radzi sobie Stanza. spaCy dokleja sąsiednie słowa („Spółka Polpharma”).
4. **Zgodność:** metody zgadzają się w 49% wskazań, a wtedy mają rację w 98%. Typowe błędy to pominięcia (reguły) oraz złe typy i granice (spaCy).
5. **Kontekst w NED:** pomaga, accuracy rośnie z 0.679 do 0.846.
6. **NIL:** zwracany, gdy:
   - nie ma kandydatów;
   - żaden kandydat nie pasuje typem ani dziedziną;
   - osoba ma imienników, a tekst niczego nie potwierdza;
   - obiekt jest mało znany.

   Dla bardzo znanych nazw NIL pojawia się za często.
7. **Propagacja błędów:** F1 relacji spada z 0.909 do 0.588 przy spaCy. Wykrywanie zdarzeń zależy od wyzwalacza, więc się nie zmienia.
8. **Czas:** reguły są najszybsze, Stanza najdokładniejsza, ale najwolniejsza i zajmuje najwięcej pamięci. Najdroższa jest Wikidata, więc cache jest konieczny.

**Ograniczenia:** test jest mały (40 tekstów), oznaczyła go jedna osoba, a relacje i zdarzenia są szukane tylko w obrębie jednego zdania.

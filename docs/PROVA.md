# Prova sul Mac: una bozza per Bohème con fonti verificate

Questa prova fa scrivere a quattro agenti (ricercatore, analista, scrittore, verificatore) una
bozza in italiano su un artista, con le fonti numerate e una scheda che dice, frase per frase,
se la fonte citata la conferma. Tutto gira sul Mac con Ollama: nessun costo, nessun account,
solo fonti pubbliche (Wikipedia in italiano e in inglese, Wikidata).

## Prima volta (una sola volta)

Nel Terminale, dalla cartella del progetto:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
ollama pull qwen3:8b          # se Ollama non è aperto: apri l'app Ollama
```

## Il comando

```bash
python -m research article --topic "Marinella Senatore"
```

Ci mette circa due minuti. Al posto del nome puoi scrivere qualsiasi artista o tema.

Per partire da una candidatura della coda di boheme-scout invece che da un nome:

```bash
python -m research article \
  --from-queue ~/progetti/goal-browser-agent/pteropod/data/out/opencall/<cartella>/review_queue.json \
  --pick 1                      # oppure --pick "Adji Dieye": posizione o nome
```

In questo caso legge anche il sito dell'artista indicato nella coda, solo se il suo
`robots.txt` lo permette.

## Cosa vedi

1. Nel Terminale, la bozza con gli identificativi delle fonti (`[S3]`), l'elenco delle fonti
   e, se ci sono, le frasi tolte perché la fonte citata non le conferma.
2. Una riga con il costo: chiamate al modello, token, `$0.00` in locale e quanto sarebbe
   costato con un'API a pagamento (prezzi di riferimento di `claude-haiku-4.5`).
3. Il percorso del file Markdown: `runs/articoli/marinella-senatore.md`. È il file da aprire:
   titolo, testo con fonti numerate `[1] [2]`, sezione **Fonti** con i link, **Scheda delle
   verifiche** (ogni frase, la sua fonte, l'esito e la motivazione del verificatore).

Vuoi controllare gli appunti prima che lo scrittore parta? Aggiungi `--review`: il programma si
ferma, mostra fatti e fonti e ti dice come continuare
(`python -m research resume <thread> --approve --out bozza.md`, oppure `--feedback "cerca anche…"`).
Lo stato è salvato in `runs/research.sqlite`, quindi puoi chiudere il Terminale e riprendere dopo.

## Caso reale: Marinella Senatore (11 dicembre 2026)

Comando lanciato: `python -m research article --topic "Marinella Senatore"`, Ollama con
`qwen3:8b` sul Mac, 9 chiamate al modello, circa 8.000 token, 2 minuti, $0.00 (≈ $0,011 ai
prezzi di riferimento). Estratto del file `runs/articoli/marinella-senatore.md`, copiato senza
modifiche:

> # Marinella Senatore: un'artista che trasforma lo spazio e il tempo
>
> *Bozza per Bohème. Ricerca: Marinella Senatore. Generata il 2026-12-11 con qwen3:8b. Frasi
> confermate dal verificatore: 6 su 6.*
>
> Marinella Senatore è un'artista visuale italiana. [1] Ha esposto in varie città tra cui Roma,
> Berlino, Madrid e Torino. [2] Ha partecipato a mostre come We Rise by Lifting Others nel 2020. [3]
> Ha esposto nel 2023 a Villa Stuck a Monaco di Baviera. [2] Ha esposto nel 2025 all'Estorick
> Collection a Londra. [2] Ha esposto nel 2026 come parte dell'Italian Capital of Culture. [2]
>
> ## Fonti
>
> 1. [Marinella Senatore (Wikidata)](https://www.wikidata.org/wiki/Q17198700), Wikidata
> 2. [Marinella Senatore](https://en.wikipedia.org/wiki/Marinella_Senatore), Wikipedia (en)
> 3. [Arturo Galansino](https://it.wikipedia.org/wiki/Arturo_Galansino), Wikipedia (it)
>
> ## Scheda delle verifiche
>
> | # | Frase | Fonti | Esito | Motivazione del verificatore |
> |---|---|---|---|---|
> | 1 | Marinella Senatore è un'artista visuale italiana. | [1] | confermata | La fonte esplicitamente afferma che Marinella Senatore è un'artista visuale italiana. |
> | 2 | Ha esposto in varie città tra cui Roma, Berlino, Madrid e Torino. | [2] | confermata | La prova esplicita che Marinella Senatore ha esposto in varie città tra cui Roma, Berlino, Madrid e Torino. |
> | 3 | Ha partecipato a mostre come We Rise by Lifting Others nel 2020. | [3] | confermata | L'evidenza esplicita che Arturo Galansino ha partecipato alla mostra 'We Rise by Lifting Others' nel 2020. |
> | … | | | | |

Ho ricontrollato a mano sulle fonti: le date e i luoghi sono giusti (Torino è il Castello di
Rivoli, 2013; L'Aquila capitale italiana della cultura 2026), e la mostra del 2020 compare nella
pagina di Arturo Galansino tra quelle da lui curate. Però la **motivazione della frase 3 è
sbagliata** (dice che a partecipare è Galansino): il verificatore ha dato l'esito giusto con un
ragionamento sbagliato. È il motivo per cui il prossimo passo è un verificatore più severo.

Seconda prova, dalla coda di boheme-scout (candidatura "Adji Dieye", bando GFI #14): delle 5
frasi scritte il verificatore ne ha **tolte 4** ("Ha ricevuto riconoscimenti…", "Ha partecipato
a diverse mostre in Europa e negli Stati Uniti", ecc.) perché l'unica fonte trovata, Wikidata, dice
solo "fotografa senegalese". La bozza finale ha una sola frase: corretto, ma poco utile. Serve
una ricerca più ampia (per esempio il sito dell'artista, se c'è e se `robots.txt` lo permette).

## Cose da sapere

- **La bozza è un punto di partenza.** Le frasi confermate sono confermate *dalla fonte citata*:
  se la fonte sbaglia, sbaglia anche la bozza. Apri i link prima di pubblicare.
- **Il titolo non è verificato** (nella seconda prova parla di "identità, memoria e cultura
  africana", che nessuna fonte dice). Va riletto a mano.
- **Il verificatore oggi è indulgente**: usa lo stesso modello che scrive. Le frasi vaghe o
  inventate le toglie (seconda prova), ma può confermare con motivazioni sbagliate (prima prova).
- **Artisti senza pagina Wikipedia** danno bozze corte: il programma non inventa per riempire.
- Se compare `Ollama model 'qwen3:8b' not reachable`, apri l'app Ollama e rilancia.

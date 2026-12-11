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
ollama pull nomic-embed-text  # per scegliere i passi delle fonti (senza, usa solo le parole)
```

## Il comando

```bash
python -m research article --topic "Marinella Senatore"
```

Ci mette due o tre minuti (la prima volta anche di più: calcola gli embedding dei testi). Al posto del nome puoi scrivere qualsiasi artista o tema.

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

## Caso reale: Marinella Senatore (11 dicembre 2026, verificatore a due stadi)

Comando lanciato: `python -m research article --topic "Marinella Senatore"`, Ollama con
`qwen3:8b` e `nomic-embed-text` sul Mac, circa 3 minuti, $0.00. Estratto del file
`runs/articoli/marinella-senatore.md`, copiato senza modifiche:

> # Marinella Senatore, un'artista visuale italiana
>
> **Marinella Senatore ha vinto il Maxxi Prize nel 2014**
>
> *Bozza per Bohème. Ricerca: Marinella Senatore. Generata il 2026-12-11 con qwen3:8b. Parti
> confermate dal verificatore (titolo, sottotitolo e frasi): 6 su 8.*
>
> Marinella Senatore è un'artista visuale italiana. [1] Marinella Senatore è nata nel 1977. [2]
> Marinella Senatore ha ricevuto il Dena Foundation Fellowship nel 2009. [2] Marinella Senatore
> ha vinto il Maxxi Prize nel 2014. [2]
>
> ## Fonti
>
> 1. [Marinella Senatore (Wikidata)](https://www.wikidata.org/wiki/Q17198700), Wikidata
> 2. [Marinella Senatore](https://en.wikipedia.org/wiki/Marinella_Senatore), Wikipedia (en)
>
> ## Scheda delle verifiche
>
> | # | Parte | Testo | Fonti | Esito | Motivazione del verificatore |
> |---|---|---|---|---|---|
> | 1 | frase | Marinella Senatore è un'artista visuale italiana. | [1] | confermata | Confermata: la fonte dice «Marinella Senatore: artista visuale italiana.». |
> | 2 | frase | Marinella Senatore è nata nel 1977. | [2] | confermata | Confermata: la fonte dice «Marinella Senatore (born 1977) is an Italian visual artist.». |
> | 3 | frase | Marinella Senatore ha esposto nel 2011 al Museo di Arte Contemporanea di Roma. | [2] | **tolta** | Non confermata: Museo, Arte, Contemporanea, Roma non compare nelle fonti citate. |
> | 4 | frase | Marinella Senatore ha ricevuto il Dena Foundation Fellowship nel 2009. | [2] | confermata | Confermata: la fonte dice «2009: Dena Foundation Fellowship». |
> | 5 | frase | Marinella Senatore ha partecipato a mostre in diversi paesi tra cui Italia, Germania e Spagna. | [2] | **tolta** | Non confermata: Italia, Germania, Spagna non compare nelle fonti citate. |
> | 6 | frase | Marinella Senatore ha vinto il Maxxi Prize nel 2014. | [2] | confermata | Confermata: la fonte dice «2014: Maxxi Prize.». |
> | 7 | titolo | Marinella Senatore, un'artista visuale italiana | [1][2] | confermata | Confermata: la fonte dice «Marinella Senatore: artista visuale italiana.». |
> | 8 | sottotitolo | Marinella Senatore ha vinto il Maxxi Prize nel 2014 | [1][2] | confermata | Confermata: la fonte dice «2014: Maxxi Prize.». |

(Le motivazioni delle righe 3 e 5 sono state scritte prima di una correzione di forma: ora
dicono «nomi assenti dalle fonti citate: …».)

Cosa è cambiato rispetto alla prima prova:

- **Ogni motivazione corrisponde all'esito e cita il passo della fonte.** Il verificatore deve
  copiare la frase della fonte; la motivazione è costruita da quella, non scritta liberamente dal
  modello. Nella prima prova una motivazione attribuiva la mostra ad Arturo Galansino pur
  confermando la frase: ora non può più succedere.
- **Titolo e sottotitolo sono verificati come le frasi** (righe 7 e 8). Un titolo non confermato
  viene sostituito dal nome del tema.
- **Il controllo automatico è severo**: le frasi 3 e 5 sono vere (la fonte inglese elenca il
  Museum of Contemporary Art of Rome nel 2011 e mostre a Berlino e Madrid), ma i nomi sono
  tradotti in italiano e non compaiono nella fonte, quindi vengono tolte. Meglio una frase vera
  in meno che una falsa in più; per recuperarle basta aprire la fonte [2].

Seconda prova, dalla coda di boheme-scout (candidatura "Adji Dieye", bando GFI #14, prima del
verificatore a due stadi): delle 5 frasi scritte ne sono state **tolte 4** ("Ha ricevuto
riconoscimenti…", "Ha partecipato a diverse mostre in Europa e negli Stati Uniti", ecc.) perché
l'unica fonte trovata, Wikidata, dice solo "fotografa senegalese". La bozza finale ha una sola
frase: corretto, ma poco utile. Serve una ricerca più ampia (per esempio il sito dell'artista, se
c'è e se `robots.txt` lo permette).

## Cose da sapere

- **La bozza è un punto di partenza.** Le frasi confermate sono confermate *dalla fonte citata*:
  se la fonte sbaglia, sbaglia anche la bozza. Apri i link prima di pubblicare.
- **Il verificatore lavora in due stadi**: prima un controllo senza modello (ogni numero, e i nomi,
  devono comparire nella fonte citata), poi il modello, che deve citare il passo e dire se la
  frase è confermata, contraddetta o assente. Su un set di frasi etichettate costruito da HotpotQA
  è molto più preciso del primo verificatore (numeri nel README), ma non è perfetto.
- **Nomi tradotti** (Roma/Rome, Monaco di Baviera/Munich) possono far togliere frasi vere quando
  la fonte è in inglese e la bozza in italiano.
- **Artisti senza pagina Wikipedia** danno bozze corte: il programma non inventa per riempire.
- Se compare `Ollama model 'qwen3:8b' not reachable`, apri l'app Ollama e rilancia.

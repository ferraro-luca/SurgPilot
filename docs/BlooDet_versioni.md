# BlooDet: descrizione delle versioni di fine-tuning

Per ogni versione: cosa cambia rispetto alla precedente e perché.

---

## v1: primo fine-tuning su CholecSeg8k

Si parte dai pesi originali di BlooDet (BlooDet-Pretrain) e si fa un fine-tuning su **CholecSeg8k**, filtrato sui frame con sangue. Tutta la rete è congelata, tranne le due teste che producono la segmentazione: il **decoder della maschera** e l'**edge generator**. La loss è **Focal + Dice** sia sulla maschera sia sugli edge, con gli edge pesati 0,5. I rami del punto di sanguinamento restano congelati, perché il dataset non ha punti annotati.

**Perché:** verificare se un adattamento leggero, limitato alle sole teste, basta a portare il modello su un dominio chirurgico diverso da quello di training.

## v2: più dati, Hemo_Cholec

Rispetto alla v1 cambia il **dataset**: si passa a **Hemo_Cholec**, cioè HemoSet unito a CholecSeg8k, diviso in train, validation e test. Il peso degli edge sale da 0,5 a **1,0**. Moduli allenati e learning rate restano quelli della v1.

**Perché:** un solo dataset offre poca varietà; unendo due fonti diverse il modello vede più condizioni di luce, strumenti e tipi di sanguinamento.

## v3: sblocco parziale dell'encoder

Oltre a decoder ed edge generator, si sbloccano gli **ultimi 6 blocchi dell'encoder** (18–23) e il **neck**, la parte che prepara le feature multiscala. Si usano **learning rate differenziati**: l'encoder si allena 10 volte più piano delle teste (6e-6 contro 6e-5), per non stravolgere le feature preaddestrate. Il peso degli edge torna a 0,5.

**Perché:** le sole teste non bastano ad adattarsi al nuovo dominio, perché le feature dell'encoder restano quelle imparate su SurgBlood. Sbloccare la parte più alta dell'encoder permette di adattare le feature, mantenendo congelate quelle di base.

## v4: loss alternative per la maschera

Si riparte dalla configurazione della v3 e si cambia **solo la loss della maschera**, in due varianti:

- **Lovász:** a Focal + Dice si aggiunge la **Lovász-hinge loss** (peso 0,5), che ottimizza direttamente l'IoU;
- **Soft IoU:** la loss diventa **20 × Focal + Dice-IoU**.

**Perché:** provare se una loss più vicina alla metrica di valutazione (IoU) migliora la precisione dei bordi del sangue.

## v5: memoria temporale, encoder protetto, augmentation

Si riparte dalla v3, con la stessa loss Focal + Dice, e si fanno tre modifiche:

1. **Memoria temporale di SAM 2 sbloccata** (`memory_attention` e `memory_encoder`, LR 5e-6): la parte che collega ogni frame ai precedenti.
2. **Encoder più protetto:** stessi blocchi 18–23 + neck, ma con LR ridotto da 6e-6 a **2e-6**.
3. **Data augmentation coerente sulla clip:** variazioni di luminosità, contrasto, saturazione e blur leggero, con **gli stessi parametri su tutti gli 8 frame** della clip, per non rompere la coerenza temporale. Maschere e punti non vengono toccati.

**Perché:** la memoria era rimasta ferma mentre encoder e decoder cambiavano; l'encoder più lento e l'augmentation servono a limitare la dimenticanza del dominio originale e ad aumentare la robustezza.

## v6: fine-tuning congiunto con SurgBlood e punto allenato

Cambia soprattutto il **training set**: a Hemo_Cholec si aggiunge **SurgBlood train**, il dataset originale di BlooDet. Le clip vengono pescate **50% da un dataset e 50% dall'altro** a ogni epoca. Poiché SurgBlood ha i punti annotati, si **sbloccano i rami del punto di sanguinamento** (decoder del punto, sua memoria, proiezioni degli offset), allenati con le loss originali di esistenza e coordinate del punto, attive **solo sulle clip SurgBlood**. Su Hemo_Cholec il punto non è annotato, e trattarlo come "assente" insegnerebbe al modello una cosa falsa. La **memoria di SAM 2 torna congelata**, mentre encoder (2e-6) e augmentation restano come nella v5. La validazione avviene su **entrambi i domini**, e il checkpoint migliore è quello con la media più alta dei due Dice.

**Perché:** nelle versioni precedenti il modello non vedeva più SurgBlood e lo dimenticava gradualmente, e il ramo del punto, congelato, perdeva precisione mentre l'encoder cambiava.

## v7: separazione tra maschera e punto

Si cambia **un solo elemento dell'architettura**. In BlooDet, quando il ramo del punto predice "nessun punto di sanguinamento", fa due cose:

- **azzera tutta la maschera del sangue**;
- dice alla memoria del video "nessun oggetto".

Nella v7 questo **interruttore è disattivato**: la maschera è decisa solo dal ramo della maschera, e il ramo del punto si occupa solo del punto. Dati, moduli allenati, learning rate e loss restano quelli della v6. In validazione si misurano anche i **falsi positivi sui frame senza sangue**.

La v7 è stata allenata in due modi:

- **v7 in cascata:** si parte dai **pesi della v6** e si allena per altre 20 epoche. È servita come esperimento esplorativo, per verificare in fretta l'idea.
- **v7 dalla baseline:** si parte da **BlooDet-Pretrain**, come la v6, con 20 epoche. In questo modo l'unica differenza rispetto alla v6 è l'interruttore, e non il training in più.

**Perché:** sangue e punto di origine sono due cose diverse, perché il sangue può essere visibile anche quando il punto è coperto o fuori campo. L'interruttore cancellava maschere corrette, e nel training quei frame non producevano nessun gradiente. Le due varianti servono a separare l'effetto dell'interruttore da quello del training in più: partire dai pesi della v6 significa aver fatto 40 epoche invece di 20.

---

## Esperimenti di controllo sulla v7

Questi due esperimenti non introducono una nuova versione: servono a capire **da dove viene** il comportamento della v7.

### Ablazione: interruttore "morbido" (solo inferenza)

Il punto predetto viene dato al decoder della maschera come **click** ("l'oggetto è qui"), e nella v7 lo riceve sempre, anche quando il modello predice che il punto non c'è. L'interruttore morbido, quando lo score predice "nessun punto", **toglie solo il click** invece di cancellare la maschera: il decoder la calcola comunque da memoria e bordi.

| Se lo score predice "nessun punto" | Click | Maschera |
|---|---|---|
| Interruttore originale (v1–v6) | dato | azzerata |
| Nessun interruttore (v7) | dato | dal decoder |
| **Interruttore morbido** | **non dato** | dal decoder |

Si prova sui pesi della v7 in cascata, solo in fase di test, senza riaddestrare.

**Perché:** verificare se i falsi positivi sui frame senza sangue sono causati dal click.

### Controllo: v6 + 20 epoche con l'interruttore acceso

Si parte dai **pesi della v6** e si allena per altre 20 epoche **esattamente come la v7 in cascata**, con un'unica differenza: l'interruttore resta **acceso**, come nella v6.

**Perché:** la v7 in cascata cambia due cose insieme rispetto alla v6: fa più training e spegne l'interruttore. Questo controllo tiene il training in più ma non spegne l'interruttore, così il confronto con la v7 in cascata misura solo l'effetto dell'interruttore, a parità di epoche.

---

## Cambio di encoder: DINOv3 chirurgico (D1, D2)

Fino alla v7 il miglioramento è arrivato dall'adattamento dei pesi. Qui si cambia invece **l'encoder**, cioè la parte della rete che trasforma l'immagine in feature: tutto il resto di BlooDet resta com'è.

**Cosa si sostituisce.** BlooDet usa **Hiera-B+**, l'encoder di SAM 2, preaddestrato su foto naturali. Al suo posto si usa **DINOv3 ViT-B/16 preaddestrato su SurgeNetXL**, una raccolta di **4,7 milioni di frame di video chirurgici**. Le dimensioni sono simili (circa 86 milioni di parametri contro circa 80): il confronto riguarda la qualità delle feature, non la grandezza del modello.

**Come si innesta.** Il resto di BlooDet (memorie, decoder della maschera, edge generator, ramo del punto) si aspetta dall'encoder **tre mappe di feature** a 128×128, 64×64 e 32×32. Hiera le produce da solo, perché è gerarchico. DINOv3 invece è un ViT "piatto": divide l'immagine in quadratini da 16×16 pixel e a 512 px produce una sola griglia 32×32, che coincide proprio con la mappa principale di BlooDet. Le due mappe più fini vengono ricostruite con una **piccola piramide nuova**: si prendono le feature dei blocchi intermedi di DINOv3 (3 e 6), che conservano più dettagli, e si ingrandiscono con convoluzioni trasposte. La mappa principale viene dall'ultimo blocco (11). Un **neck** dello stesso tipo di SAM 2 porta poi tutte le mappe a 256 canali, il formato atteso da BlooDet.

**Pesi di partenza.**

| Parte | Pesi iniziali |
|---|---|
| Encoder DINOv3 | SurgeNetXL (chirurgico) |
| Piramide e neck | nuovi, inizializzati a caso |
| Memorie, decoder della maschera, edge generator, ramo del punto | BlooDet-Pretrain, come nella v7 dalla baseline |

**Training in due fasi.**

1. **Warm-up (2 epoche):** si allenano **solo piramide e neck**. Sono gli unici pezzi casuali e all'inizio producono feature senza senso: allenare subito anche le teste le rovinerebbe.
2. **Training (23 epoche):** si allenano piramide, neck, decoder della maschera, edge generator e ramo del punto, con la ricetta della v7 dalla baseline (stessi dati, bilanciamento 50/50, loss, learning rate, interruttore spento).

**Le due varianti.**

- **D1:** DINOv3 resta **completamente congelato**.
- **D2:** in fase 2 si sbloccano anche gli **ultimi 3 blocchi su 12** di DINOv3, con un learning rate molto basso (2e-6), lo stesso criterio usato per Hiera dalla v3 in poi (ultimo 25% dei blocchi).

**Perché:** con i pesi non ci si muoveva più di qualche decimo su SurgBlood, quindi la leva rimasta era l'encoder. Gli studi sui modelli chirurgici mostrano che il preaddestramento su dati chirurgici migliora la segmentazione rispetto a quello su immagini generiche. Il confronto con la **v7 dalla baseline** è diretto, perché ricetta e inizializzazione delle teste sono le stesse e cambia solo l'encoder. D1 dice se le feature chirurgiche sono migliori **così come sono**, D2 se conviene anche **adattarle** al nostro compito.

---

## v8: heatmap del punto di sanguinamento (esplorativa)

Si parte dai **pesi della v7 dalla baseline** e si cambia il modo in cui il modello **localizza il punto di sanguinamento**, che è la sua parte più debole.

**Come funziona oggi il punto.** Il ramo del punto contiene un decoder dello stesso tipo di SAM, che produce due uscite:

- un piccolo MLP che restituisce direttamente **due numeri, le coordinate (x, y)** del punto. È il metodo usato da BlooDet;
- una **mappa 128×128**, che il decoder calcola ma che BlooDet **scarta**: non viene mai usata né allenata.

**Cosa cambia nella v8.** La mappa 128×128 viene allenata come **heatmap**: una mappa che si "illumina" dove si trova il punto di sanguinamento.

- **Target:** per ogni frame con il punto annotato si costruisce una piccola macchia gaussiana centrata sul punto vero. Nei frame senza punto il target è una mappa tutta a zero.
- **Loss:** la heatmap viene confrontata con il target con una *focal loss*, la loss standard per questo tipo di mappe (CenterNet). Come per gli altri termini del punto, è attiva **solo sulle clip SurgBlood**, le uniche con i punti annotati.
- **Avvio graduale:** la mappa non è mai stata allenata, quindi il peso della sua loss sale da 0 a 1 nelle prime 2 epoche, per non disturbare il resto della rete mentre impara.
- **L'MLP resta** e continua a essere allenato come prima: heatmap e MLP imparano insieme, dallo stesso decoder.

**Tre modi di leggere il punto.** Dallo stesso modello si possono ricavare tre punti diversi:

| Lettura | Come si ottiene il punto |
|---|---|
| **MLP** | le coordinate dell'MLP, come nella v7 |
| **Heatmap** | il picco della heatmap |
| **Fusione** | la media tra MLP e heatmap, con più peso alla heatmap quando il suo picco è netto |

**Il click alla maschera.** Il punto viene usato anche come click per il decoder della maschera. **Durante il training il click arriva sempre dall'MLP**: all'inizio la heatmap non sa ancora nulla e darebbe click casuali, che peggiorerebbero la maschera. Nel test si prova invece il click da tutte le letture, più un **oracolo** (il punto vero, dalle annotazioni) che indica quanto potrebbe guadagnare la maschera con un punto perfetto.

Il resto è come nella v7 dalla baseline: stessi dati e bilanciamento, interruttore spento, loss della maschera. L'encoder è **congelato** e si allenano decoder della maschera, edge generator e ramo del punto, per 20 epoche.

**Perché:** l'MLP comprime l'intera immagine in due numeri e perde l'informazione spaziale, e infatti il punto è poco preciso (PCK-2 al 14–18%). Con la heatmap ogni pixel riceve un segnale di supervisione, ed è l'approccio standard per localizzare punti (stima della posa, landmark anatomici). La versione è **esplorativa**: serve a scegliere quale lettura del punto usare, e se dare alla maschera il click da MLP, heatmap o fusione. La scelta verrà poi applicata in una versione ufficiale allenata dalla baseline.

## Matrice riassuntiva

| | v1 | v2 | v3 | v4 | v5 | v6 | v7 cascata | v7 baseline | Controllo | D1 | D2 | v8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Dati** | CholecSeg8k | Hemo_Cholec | Hemo_Cholec | Hemo_Cholec | Hemo_Cholec | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood | Hemo_Cholec + SurgBlood |
| **Pesi di partenza** | Pretrain | Pretrain | Pretrain | Pretrain | Pretrain | Pretrain | **v6** | Pretrain | **v6** | Pretrain (teste) | Pretrain (teste) | **v7 baseline** |
| **Encoder** | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | Hiera-B+ | **DINOv3 chirurgico** | **DINOv3 chirurgico** | Hiera-B+ |
| **Decoder maschera + edge** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Encoder allenato** | — | — | 18–23 + neck (6e-6) | 18–23 + neck (6e-6) | 18–23 + neck (2e-6) | 18–23 + neck (2e-6) | 18–23 + neck (2e-6) | 18–23 + neck (2e-6) | 18–23 + neck (2e-6) | solo piramide + neck nuovi | piramide + neck + ultimi 3 blocchi (2e-6) | — (congelato) |
| **Memoria SAM 2** | — | — | — | — | ✓ (5e-6) | — | — | — | — | — | — | — |
| **Rami del punto** | — | — | — | — | — | ✓ (6e-5) | ✓ (6e-5) | ✓ (6e-5) | ✓ (6e-5) | ✓ (6e-5) | ✓ (6e-5) | ✓ (6e-5) + **heatmap** |
| **Loss maschera** | Focal + Dice | Focal + Dice | Focal + Dice | + Lovász / Soft IoU | Focal + Dice | Focal + Dice | Focal + Dice | Focal + Dice | Focal + Dice | Focal + Dice | Focal + Dice | Focal + Dice |
| **Peso edge** | 0,5 | 1,0 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 | 0,5 |
| **Loss del punto** | — | — | — | — | — | ✓ (solo SurgBlood) | ✓ (solo SurgBlood) | ✓ (solo SurgBlood) | ✓ (solo SurgBlood) | ✓ (solo SurgBlood) | ✓ (solo SurgBlood) | ✓ + **heatmap** (solo SurgBlood) |
| **Augmentation** | — | — | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Interruttore punto → maschera** | attivo | attivo | attivo | attivo | attivo | attivo | **spento** | **spento** | attivo | **spento** | **spento** | **spento** |
| **Epoche** | 20 | 20 | 20 | 20 | 20 | 20 | 20 (+20 della v6) | 20 | 20 (+20 della v6) | 25 (2 warm-up) | 25 (2 warm-up) | 20 (+20 della v7 baseline) |

L'ablazione dell'interruttore morbido non compare nella matrice: usa i pesi della v7 in cascata e cambia solo il comportamento in inferenza.

---

# Risultati

## 1. Protocollo sperimentale

**Dataset di test.**

- **SurgBlood test**: il test set ufficiale di BlooDet, 20 video e 886 frame. Ha maschere del sangue e punti di sanguinamento annotati. È il benchmark del paper originale (dominio *in-domain*). Per l'analisi dei frame si divide in tre gruppi:
  - 607 frame con sangue e con il punto annotato;
  - 166 frame con sangue ma senza punto visibile;
  - 113 frame senza sangue.
- **Hemo_Cholec test**: 4 video e 371 frame. Due video vengono da HemoSet (chirurgia su maiale, 211 frame) e due da CholecSeg8k (colecistectomia umana, 160 frame). Ha solo le maschere. È il dominio su cui adattiamo il modello.

**Dati di training e validazione.**

- **Hemo_Cholec train**: 759 clip da 8 frame.
- **SurgBlood train**: 3160 clip, dal training set originale. Usato dalla v6 in poi.
- La validazione usa uno split per paziente (20% dei frame) di entrambi i dataset. Il checkpoint "best" è quello con la media più alta dei due Dice di validazione.
- Lo split di validazione di SurgBlood fa parte dei dati su cui è stato preaddestrato BlooDet-Pretrain. Per questo è **ottimista**, in particolare sull'esistenza del punto e sui falsi positivi, e le conclusioni si basano sul **test**.

**Metriche.**

| Metrica | Definizione |
|---|---|
| **Dice / IoU** | calcolati sulla classe "sangue" accumulando i pixel di tutti i frame del test (non media per video). Soglia 0,5 sulla probabilità, un solo forward |
| **PCK-2 / 5 / 10** | percentuale di frame con punto annotato in cui il punto predetto cade entro il 2%, 5% o 10% del lato dell'immagine (10, 26 e 51 pixel su 512) |
| **Esistenza** | percentuale di frame in cui il modello indovina se il punto c'è o no (nei log: `precision_exist`) |
| **FP frame vuoti** | percentuale dei 113 frame senza sangue in cui il modello predice almeno un pixel di sangue |

Tutti i valori sono in percentuale. "—" indica una misura non disponibile.

## 2. Risultati principali

**Tabella 1.** Confronto tra le versioni sui due test set.

| Modello | Pesi di partenza | SurgBlood Dice | SurgBlood IoU | PCK-2 / 5 / 10 | Hemo_Cholec Dice | Hemo_Cholec IoU |
|---|---|---|---|---|---|---|
| BlooDet-Pretrain (baseline) | — | 78,75 | 64,95 | 18,1 / 56,0 / 83,7 | 52,04 | — |
| v1 | Pretrain | 77,41 | — | — | 59,16 | — |
| v2 | Pretrain | 78,31 | — | — | 68,14 | 51,52¹ |
| v3 | Pretrain | 77,32 | 63,02 | 13,2 / 51,7 / 83,0 | 77,44 | 63,18 |
| v4 (Lovász) | Pretrain | 76,93 | 62,50 | — | — | — |
| v5 | Pretrain | 76,91 | 62,48 | 14,2 / 53,4 / 82,7 | 77,21 | 62,88 |
| v6 | Pretrain | 78,32 | 64,37 | 13,5 / 54,9 / 87,5 | 76,94 | 62,53 |
| v7 dalla baseline (best) | Pretrain | 78,31 | 64,35 | 16,0 / **57,3** / 86,3 | 76,84 | 62,39 |
| v7 dalla baseline (last) | Pretrain | 77,72 | 63,56 | 16,1 / 54,5 / 84,7 | **78,47** | **64,56** |
| Controllo v6 + 20 ep. (best) | v6 | 78,53 | 64,64 | 16,2 / 54,4 / 86,0 | 78,20 | 64,20 |
| **v7 in cascata** (best) | v6 | **79,00** | **65,28** | 14,2 / 56,3 / 85,7 | 76,95 | 62,53 |

¹ IoU dal log della run `Hemo_Cholec_metrics_Finetuned_Hemo_Cholec_v2`, dove il Dice corrispondente è 68,00 (leggermente diverso dal 68,14 riportato).

Per la v4 i log disponibili contengono solo la variante Lovász su SurgBlood (e su HemoSet da solo, non sull'intero Hemo_Cholec). I valori mancanti (—) non sono presenti nei log disponibili.

**Osservazioni.**

- **Adattamento a Hemo_Cholec.** Tutte le versioni dalla v3 in poi passano da 52 a circa 77–78 di Dice su Hemo_Cholec (+25 punti). Lo sblocco degli ultimi blocchi dell'encoder (v3) è il passaggio decisivo.
- **Dimenticanza di SurgBlood.** Fino alla v5, l'adattamento a Hemo_Cholec costa da 1 a 2 punti su SurgBlood (78,75 → 76,91). Aggiungere SurgBlood al training (v6) recupera quasi tutto (78,32).
- **Miglior modello su SurgBlood.** La v7 in cascata (79,00 / 65,28) è l'unico modello che supera la baseline sul benchmark originale, mantenendo +25 punti su Hemo_Cholec.
- **Punto.** Il PCK-5 resta intorno a 54–57 in tutte le versioni e il PCK-2 resta basso (13–18): la localizzazione precisa del punto è il punto debole del modello.

## 3. Analisi dell'interruttore punto → maschera

Per capire **perché** la v7 in cascata migliora, si confrontano quattro modelli che differiscono solo per due fattori: le epoche di training (20 o 40) e l'interruttore (acceso o spento).

**Tabella 2.** Effetto dell'interruttore e del training aggiuntivo (test SurgBlood, checkpoint best).

| Modello | Epoche totali | Interruttore | Dice | Dice frame con sangue e punto | Dice frame con sangue senza punto | FP frame vuoti | Hemo_Cholec Dice |
|---|---|---|---|---|---|---|---|
| v6 | 20 | acceso | 78,32 | — | — | 45 | 76,94 |
| v7 dalla baseline | 20 | spento | 78,31 | 78,86 | **79,27** | 93,8 | 76,84 |
| Controllo v6 + 20 ep. | 40 | acceso | 78,53 | 79,42 | 76,84 | **44,2** | **78,20** |
| v7 in cascata | 40 | spento | **79,00** | **79,65** | 79,00 | 61,9 | 76,95 |

**Osservazioni.**

1. **A parità di 20 epoche, spegnere l'interruttore non cambia il Dice complessivo** (78,32 contro 78,31), ma fa salire i falsi positivi sui frame senza sangue dal 45% al 94%.
2. **L'interruttore danneggia i frame con sangue ma senza punto visibile.** A parità di 40 epoche, il Dice su questi frame è 76,84 con l'interruttore acceso e 79,00 spento (**−2,2 punti**). È esattamente il caso previsto: il ramo del punto dice "nessun punto" e l'interruttore cancella una maschera corretta.
3. **L'interruttore riduce invece i falsi positivi** sui frame senza sangue: 44% acceso contro 62% spento.
4. **Il guadagno della v7 in cascata ha due componenti.** Rispetto alla v6 (+0,68 di Dice su SurgBlood):
   - circa **+0,2** viene dal training aggiuntivo (v6 → controllo);
   - circa **+0,5** viene dallo spegnimento dell'interruttore (controllo → v7 in cascata).
   Il training aggiuntivo funziona come un secondo ciclo del learning rate triangolare, cioè una ripartenza ("warm restart").
5. **Su Hemo_Cholec il quadro è meno netto.** Il controllo (78,20) e la v7 dalla baseline (last, 78,47) superano la v7 in cascata (76,95). Il test ha però solo 4 video, quindi differenze di 1–1,5 punti sono vicine al rumore.

**Conclusione.** Nessuna delle due varianti è migliore su tutto. Con l'interruttore spento la maschera è migliore quando il punto non è visibile; con l'interruttore acceso ci sono meno falsi positivi sui frame vuoti. L'interruttore originale usa la domanda sbagliata ("c'è il punto?") per decidere se mostrare la maschera; la domanda giusta sarebbe "c'è sangue?". Questo motiva un interruttore basato sulla presenza di sangue, da studiare come passo successivo.

## 4. Ablazione: interruttore morbido

**Tabella 3.** v7 in cascata, stessi pesi, cambia solo la regola del click in inferenza.

| Variante | Dice | Dice frame con sangue e punto | Dice frame con sangue senza punto | FP frame vuoti | PCK-5 | Hemo_Cholec Dice |
|---|---|---|---|---|---|---|
| Click sempre dato (v7) | 79,00 | 79,65 | 79,00 | 61,9 | 56,3 | 76,95 |
| **Interruttore morbido** | 79,04 | 79,64 | 78,99 | 59,3 | 56,3 | 77,01 |

Nessun effetto misurabile. Il motivo è che l'interruttore **scatta raramente**: decide in base alla *predizione* dello score di esistenza, che dice "nessun punto" solo in **87** dei **279** frame senza punto (accuratezza dell'esistenza sul test: 75%). Inoltre la maschera dipende poco dal click: il Dice è quasi uguale sui frame con e senza punto. I falsi positivi sui frame vuoti non sono quindi causati dal click, e l'interruttore morbido non viene adottato.

## 5. Analisi per sorgente di Hemo_Cholec

**Tabella 4.** v6 sui due sotto-insiemi del test di Hemo_Cholec.

| Sorgente | Video | Frame | Dice | IoU |
|---|---|---|---|---|
| HemoSet (maiale) | 2 | 211 | 76,57 | 62,04 |
| CholecSeg8k (umano) | 2 | 160 | 77,34 | 63,05 |
| Hemo_Cholec (totale) | 4 | 371 | 76,94 | 62,53 |

Le due sorgenti hanno prestazioni simili (meno di 1 punto di differenza): il fine-tuning congiunto non favorisce un dominio a scapito dell'altro. Con 2 video per sorgente, la differenza non è significativa.

## 6. Cambio di encoder (D1, D2)

**Tabella 5.** Encoder DINOv3 chirurgico contro Hiera-B+, con la stessa ricetta di training (test set).

| Modello | Checkpoint | SurgBlood Dice | SurgBlood IoU | PCK-2 / 5 / 10 | FP frame vuoti | Hemo_Cholec Dice | Hemo_Cholec IoU |
|---|---|---|---|---|---|---|---|
| **v7 dalla baseline (Hiera)** | best (ep. 6) | **78,31** | **64,35** | 16,0 / **57,3** / **86,3** | 93,8 | 76,84 | 62,39 |
| v7 dalla baseline (Hiera) | last | 77,72 | 63,56 | 16,1 / 54,5 / 84,7 | 93,8 | **78,47** | **64,56** |
| D1: DINOv3 congelato | best (ep. 2) | 67,17 | 50,57 | 0,8 / 4,8 / 23,1 | 100 | 74,91 | 59,88 |
| D1: DINOv3 congelato | last | 61,22 | 44,11 | 7,9 / 34,9 / 68,2 | 83,2 | 77,75 | 63,60 |
| D2: ultimi 3 blocchi sbloccati | best (ep. 14) | 57,81 | 40,65 | 7,4 / 33,8 / 66,2 | 89,4 | 77,41 | 63,15 |
| D2: ultimi 3 blocchi sbloccati | last | 57,53 | 40,38 | 8,4 / 33,3 / 72,5 | 61,1 | 77,60 | 63,40 |

**Osservazioni.**

- **Su SurgBlood DINOv3 è nettamente peggiore:** il miglior risultato (D1 best, 67,17) è 11 punti sotto Hiera, D2 oltre 20 punti sotto. Anche il punto peggiora molto (PCK-5 circa 33 contro circa 57). In validazione SurgBlood era rimasto intorno a 0,45 per tutto il training, contro 0,89 di Hiera.
- **Su Hemo_Cholec DINOv3 è alla pari con Hiera** (77,4–77,8 contro 76,8–78,5).
- **Più il modello si allena, peggio va su SurgBlood.** Il risultato migliore di D1 è all'epoca 2, quando le teste erano ancora quelle originali di BlooDet; poi, mentre si adattano alle nuove feature, SurgBlood scende (67 → 61). Sbloccare anche l'encoder (D2) peggiora ancora.
- **Il modello impara, ma non generalizza su SurgBlood:** nelle ultime epoche la loss di training della maschera su SurgBlood è vicina a quella di Hiera (0,23 contro 0,19), e su Hemo_Cholec è addirittura più bassa (0,09 contro 0,13).

**Interpretazione.** Il confronto su SurgBlood non è alla pari. Encoder e teste di BlooDet sono stati allenati dagli autori su SurgBlood per un training completo; con DINOv3 le teste devono re-imparare SurgBlood su feature nuove in 23 epoche, con metà delle clip per epoca, e perdono gran parte di ciò che sapevano. Su Hemo_Cholec, dove anche Hiera è stato adattato solo con i nostri fine-tuning, i due encoder si equivalgono.

**Conclusione.** Il cambio di encoder non porta vantaggi con il nostro budget di training: il preaddestramento chirurgico da solo non compensa la perdita del training originale su SurgBlood. La direzione DINOv3 viene abbandonata e si torna a Hiera-B+.

## 7. Heatmap del punto (v8)

*In corso.* Verranno riportati, sullo stesso checkpoint:

- il PCK delle tre letture del punto (MLP, heatmap, fusione);
- il Dice su SurgBlood e Hemo_Cholec con il click alla maschera da MLP, heatmap, fusione e oracolo (punto vero).

Il riferimento è la **v7 dalla baseline**, punto di partenza della v8.

## 8. Limiti

- **Test di Hemo_Cholec piccolo.** 4 video: le differenze sotto 1–1,5 punti di Dice non sono affidabili.
- **Validazione di SurgBlood ottimista.** Lo split di validazione è stato visto da BlooDet-Pretrain. Le stime di esistenza del punto e di falsi positivi sui frame vuoti fatte in validazione non corrispondono a quelle del test, e la scelta del checkpoint "best" ne risente.
- **Un solo seed per esperimento.** Ogni configurazione è stata allenata una volta: differenze di pochi decimi possono dipendere dalla casualità del training.
